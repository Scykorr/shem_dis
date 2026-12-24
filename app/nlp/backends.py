from __future__ import annotations

from typing import Any, Protocol

POSITIVE = ("рост", "успех", "поддерж", "улучш", "открыл", "побед")
NEGATIVE = ("пожар", "авар", "кризис", "протест", "смерт", "обвал", "скандал")
RUBRIC_HINTS = {
    "происшеств": "Происшествия",
    "пожар": "Происшествия",
    "погод": "Погода",
    "снег": "Погода",
    "школ": "Образование и культура",
    "больниц": "Здравоохранение",
    "губернатор": "Власть",
}


class NlpBackend(Protocol):
    model_version: str

    def annotate(self, text: str, *, target_keywords: list[str]) -> dict[str, Any]: ...


class RuleBasedBackend:
    model_version = "rule-based-v1"

    def annotate(self, text: str, *, target_keywords: list[str]) -> dict[str, Any]:
        blob = (text or "").lower()
        sentiment = "NEUTRAL"
        if any(token in blob for token in NEGATIVE):
            sentiment = "NEGATIVE"
        elif any(token in blob for token in POSITIVE):
            sentiment = "POSITIVE"
        rubric = "Не указана"
        for hint, label in RUBRIC_HINTS.items():
            if hint in blob:
                rubric = label
                break
        entities = [key for key in target_keywords if key and key.lower() in blob]
        return {
            "rubric": rubric,
            "rubric_confidence": 0.55 if rubric != "Не указана" else 0.2,
            "general_sentiment": sentiment,
            "sentiment_confidence": 0.6,
            "mentions_target": bool(entities),
            "target_entities": entities,
            "model_version": self.model_version,
        }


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
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Для GPU NLP установите extra: pip install -e .[nlp]") from exc
        device = 0 if torch.cuda.is_available() else -1
        self.model_version = f"hf:{sentiment_model}"
        self._sentiment = pipeline("sentiment-analysis", model=sentiment_model, device=device)
        self._embed = pipeline("feature-extraction", model=rubric_model, device=device)
        self._fallback = RuleBasedBackend()

    def annotate(self, text: str, *, target_keywords: list[str]) -> dict[str, Any]:
        base = self._fallback.annotate(text, target_keywords=target_keywords)
        label = "NEUTRAL"
        confidence = 0.0
        try:
            pred = self._sentiment((text or "")[:512])[0]
            raw = str(pred.get("label") or "").upper()
            confidence = float(pred.get("score") or 0.0)
            if "POS" in raw:
                label = "POSITIVE"
            elif "NEG" in raw:
                label = "NEGATIVE"
            else:
                label = "NEUTRAL"
        except Exception:
            label = base["general_sentiment"]
            confidence = base["sentiment_confidence"]
        base.update(
            {
                "general_sentiment": label,
                "sentiment_confidence": confidence,
                "model_version": self.model_version,
            }
        )
        return base


def build_backend(kind: str = "rule") -> NlpBackend:
    if kind in {"hf", "gpu", "transformers"}:
        return HuggingFaceBackend()
    return RuleBasedBackend()
