from __future__ import annotations

from typing import Any, Protocol

from app.nlp.rubrics import RUBRICS, classify_rubric_by_keywords, keyword_boosts

POSITIVE = ("рост", "успех", "поддерж", "улучш", "открыл", "побед")
NEGATIVE = ("пожар", "авар", "кризис", "протест", "смерт", "обвал", "скандал")


class NlpBackend(Protocol):
    model_version: str

    def annotate(self, text: str, *, target_keywords: list[str]) -> dict[str, Any]: ...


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


class RuleBasedBackend:
    model_version = "rule-based-v1"

    def annotate(self, text: str, *, target_keywords: list[str]) -> dict[str, Any]:
        rubric, confidence = classify_rubric_by_keywords(text)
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

    def predict_batch(self, texts: list[str], *, target_keywords: list[str]) -> list[dict[str, Any]]:
        return [self.annotate(text, target_keywords=target_keywords) for text in texts]


def l2_normalize(matrix):
    import numpy as np

    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr) or 1.0
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def score_rubric_embeddings(text_embeddings, prototype_embeddings, texts: list[str]) -> list[dict[str, Any]]:
    import numpy as np

    texts_n = l2_normalize(text_embeddings)
    proto_n = l2_normalize(prototype_embeddings)
    sims = texts_n @ proto_n.T
    results = []
    for index, text in enumerate(texts):
        scores = sims[index].astype(float)
        boosts = np.asarray(keyword_boosts(text), dtype=float)
        boosted = scores + boosts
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
        sentiment_model: str = "blanchefort/rubert-base-cased-sentiment",
        rubric_model: str = "cointegrated/rubert-tiny2",
    ):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer, pipeline
        except ImportError as exc:
            raise RuntimeError("Для GPU NLP установите extra: pip install -e .[nlp]") from exc
        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_version = f"hf:{sentiment_model}+{rubric_model}"
        self._sentiment = pipeline(
            "sentiment-analysis",
            model=sentiment_model,
            device=0 if self.device.type == "cuda" else -1,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(rubric_model)
        self._embed = AutoModel.from_pretrained(rubric_model).to(self.device)
        self._embed.eval()
        self._prototype_embeddings = self._encode_texts([item.prototype_text for item in RUBRICS])

    def _encode_texts(self, texts: list[str]):
        import numpy as np

        torch = self._torch
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            output = self._embed(**encoded)
        hidden = output.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts
        return l2_normalize(pooled.detach().cpu().numpy())

    def predict_batch(self, texts: list[str], *, target_keywords: list[str]) -> list[dict[str, Any]]:
        safe_texts = [text or "" for text in texts]
        embeddings = self._encode_texts(safe_texts) if safe_texts else []
        rubric_rows = score_rubric_embeddings(embeddings, self._prototype_embeddings, safe_texts) if safe_texts else []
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
                rubric, confidence = "Не указана", 0.0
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

    def annotate(self, text: str, *, target_keywords: list[str]) -> dict[str, Any]:
        return self.predict_batch([text], target_keywords=target_keywords)[0]


def build_backend(kind: str = "rule") -> NlpBackend:
    if kind in {"hf", "gpu", "transformers"}:
        return HuggingFaceBackend()
    return RuleBasedBackend()
