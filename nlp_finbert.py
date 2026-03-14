from functools import lru_cache

from .config import FINBERT_MODEL, USE_FINBERT


@lru_cache(maxsize=1)
def _load_pipeline():
    if not USE_FINBERT:
        return None

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)

    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        top_k=None,
    )


def finbert_scores(text: str) -> dict[str, float]:
    if not isinstance(text, str) or not text.strip():
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "net": 0.0}

    pipe = _load_pipeline()
    if pipe is None:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "net": 0.0}

    result = pipe(text[:512])

    if not result:
        return {"positive": 0.0, "negative": 0.0, "neutral": 1.0, "net": 0.0}

    # Compatibilidad con distintos formatos de salida de transformers
    if isinstance(result, list) and len(result) > 0:
        if isinstance(result[0], dict):
            rows = result
        elif isinstance(result[0], list):
            rows = result[0]
        else:
            rows = []
    else:
        rows = []

    scores = {"positive": 0.0, "negative": 0.0, "neutral": 0.0}

    for row in rows:
        if not isinstance(row, dict):
            continue

        label = str(row.get("label", "")).lower()
        score = float(row.get("score", 0.0))

        if "pos" in label:
            scores["positive"] = score
        elif "neg" in label:
            scores["negative"] = score
        else:
            scores["neutral"] = score

    scores["net"] = scores["positive"] - scores["negative"]
    return scores
