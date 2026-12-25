from __future__ import annotations

import os
from typing import Any, Protocol

from app.nlp.rubrics import (
    EMPTY_RUBRIC,
    RUBRICS,
    apply_domain_guards_to_scores,
    classify_rubric_by_keywords,
    keyword_boosts,
)

POSITIVE = ("рост", "успех", "поддерж", "улучш", "открыл", "побед")
NEGATIVE = ("пожар", "авар", "кризис", "протест", "смерт", "обвал", "скандал")
DEFAULT_SENTIMENT_MODEL = "blanchefort/rubert-base-cased-sentiment"
DEFAULT_RUBRIC_MODEL = "intfloat/multilingual-e5-base"
RULESET_VERSION = "r2"


class NlpBackend(Protocol):
    model_version: str

    def annotate(self, text: str, *, target_keywords: list[str], title: str | None = None) -> dict[str, Any]: ...


def _sentiment_from_text(text: str) -> tuple[str, float]:
    blob = (text or "").lower()
    if any(token in blob for token in NEGATIVE):
        return "NEGATIVE", 0.6
    if any(token in blob for token in POSITIVE):
        return "POSITIVE", 0.6
    return "NEUTRAL", 0.6


def _target_entities(text: str, target_keywords: list[str]) -> list[str]:
    blob = (text or "").lower()
    return [key for key in target_keywords if key and key.lower() in blob]


def uses_e5_prefixes(model_name: str) -> bool:
    return "e5" in (model_name or "").lower()


def e5_prefixed_texts(texts: list[str], *, query: bool) -> list[str]:
    prefix = "query: " if query else "passage: "
    return [prefix + (text or "") for text in texts]


class RuleBasedBackend:
    model_version = "rule-based-v3"

    def annotate(self, text: str, *, target_keywords: list[str], title: str | None = None) -> dict[str, Any]:
        rubric, confidence = classify_rubric_by_keywords(text, title=title)
        sentiment, sentiment_confidence = _sentiment_from_text(text)
        entities = _target_entities(text, target_keywords)
        return {
            "rubric": rubric,
            "rubric_confidence": confidence,
            "general_sentiment": sentiment,
            "sentiment_confidence": sentiment_confidence,
            "mentions_target": bool(entities),
            "target_entities": entities,
            "model_version": self.model_version,
        }

    def predict_batch(
        self,
        texts: list[str],
        *,
        target_keywords: list[str],
        titles: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        titles = titles or [None] * len(texts)
        return [
            self.annotate(text, target_keywords=target_keywords, title=title)
            for text, title in zip(texts, titles)
        ]


def l2_normalize(matrix):
    import numpy as np

    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr) or 1.0
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def score_rubric_embeddings(
    text_embeddings,
    prototype_embeddings,
    texts: list[str],
    titles: list[str] | None = None,
) -> list[dict[str, Any]]:
    import numpy as np

    texts_n = l2_normalize(text_embeddings)
    proto_n = l2_normalize(prototype_embeddings)
    sims = texts_n @ proto_n.T
    titles = titles or [None] * len(texts)
    results = []
    for index, text in enumerate(texts):
        title = titles[index]
        scores = sims[index].astype(float)
        boosts = np.asarray(keyword_boosts(text, title=title), dtype=float)
        boosted = apply_domain_guards_to_scores(scores + boosts, text, title=title)
        best = int(np.argmax(boosted))
        raw = float(boosted[best])
        confidence = max(0.0, min(1.0, (raw + 1.0) / 2.0))
        results.append({"rubric": RUBRICS[best].name, "rubric_confidence": confidence})
    return results


class HuggingFaceBackend:
    """Optional GPU backend. Imported only when extras [nlp] are installed."""

    def __init__(
        self,
        *,
        sentiment_model: str | None = None,
        rubric_model: str | None = None,
    ):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer, pipeline
        except ImportError as exc:
            raise RuntimeError("Для GPU NLP установите extra: pip install -e .[nlp]") from exc
        sentiment_model = sentiment_model or os.environ.get("MAHD_SENTIMENT_MODEL") or DEFAULT_SENTIMENT_MODEL
        rubric_model = rubric_model or os.environ.get("MAHD_RUBRIC_MODEL") or DEFAULT_RUBRIC_MODEL
        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sentiment_model = sentiment_model
        self.rubric_model = rubric_model
        self.model_version = f"hf:{sentiment_model}+{rubric_model}+{RULESET_VERSION}"
        self._sentiment = pipeline(
            "sentiment-analysis",
            model=sentiment_model,
            device=0 if self.device.type == "cuda" else -1,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(rubric_model)
        model_kwargs = {}
        if self.device.type == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
        self._embed = AutoModel.from_pretrained(rubric_model, **model_kwargs).to(self.device)
        self._embed.eval()
        self._prototype_embeddings = self._encode_texts(
            [item.prototype_text for item in RUBRICS],
            query=False,
        )

    def prepare_embed_texts(self, texts: list[str], *, query: bool) -> list[str]:
        if uses_e5_prefixes(self.rubric_model):
            return e5_prefixed_texts(texts, query=query)
        return [text or "" for text in texts]

    def _encode_texts(self, texts: list[str], *, query: bool):
        torch = self._torch
        prepared = self.prepare_embed_texts(texts, query=query)
        encoded = self._tokenizer(
            prepared,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = self._embed(**encoded)
            else:
                output = self._embed(**encoded)
        hidden = output.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts
        return l2_normalize(pooled.detach().float().cpu().numpy())

    def predict_batch(
        self,
        texts: list[str],
        *,
        target_keywords: list[str],
        titles: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        safe_texts = [text or "" for text in texts]
        safe_titles = list(titles or [""] * len(safe_texts))
        embed_texts = [
            f"{title}. {text}".strip(". ") if title and title not in (text or "") else (text or title or "")
            for text, title in zip(safe_texts, safe_titles)
        ]
        embeddings = self._encode_texts(embed_texts, query=True) if embed_texts else []
        rubric_rows = (
            score_rubric_embeddings(embeddings, self._prototype_embeddings, safe_texts, titles=safe_titles)
            if safe_texts
            else []
        )
        sentiments = self._sentiment([text[:512] for text in safe_texts], batch_size=min(32, max(1, len(safe_texts))))
        results = []
        for text, rubric_row, pred in zip(safe_texts, rubric_rows, sentiments):
            raw = str(pred.get("label") or "").upper()
            if "POS" in raw:
                sentiment = "POSITIVE"
            elif "NEG" in raw:
                sentiment = "NEGATIVE"
            else:
                sentiment = "NEUTRAL"
            entities = _target_entities(text, target_keywords)
            rubric = rubric_row["rubric"]
            confidence = rubric_row["rubric_confidence"]
            if not text.strip():
                rubric, confidence = EMPTY_RUBRIC, 0.0
            results.append(
                {
                    "rubric": rubric,
                    "rubric_confidence": confidence,
                    "general_sentiment": sentiment,
                    "sentiment_confidence": float(pred.get("score") or 0.0),
                    "mentions_target": bool(entities),
                    "target_entities": entities,
                    "model_version": self.model_version,
                }
            )
        return results

    def annotate(self, text: str, *, target_keywords: list[str], title: str | None = None) -> dict[str, Any]:
        return self.predict_batch([text], target_keywords=target_keywords, titles=[title or ""])[0]


def build_backend(kind: str = "rule") -> NlpBackend:
    if kind in {"hf", "gpu", "transformers"}:
        return HuggingFaceBackend()
    return RuleBasedBackend()
