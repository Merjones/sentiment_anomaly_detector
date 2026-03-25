import numpy as np
from datetime import datetime
from transformers import pipeline

from conversation_state import NEG_PROB, NEU_PROB, POS_PROB, MSG_LEN, LOG_LATENCY

# Load once at module level — not reloaded on every function call
_sentiment_pipeline = pipeline(
    task="text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment",
    top_k=None,  # return scores for all three labels
)

_LABEL_MAP = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
}


def get_sentiment(text: str) -> dict:
    """
    Run sentiment inference on text.

    Returns:
        {"negative": float, "neutral": float, "positive": float}
        Values are softmax probabilities that sum to 1.
    """
    results = _sentiment_pipeline(text, truncation=True, max_length=512)
    # results is a list of lists when top_k=None: [[{label, score}, ...]]
    return {_LABEL_MAP[item["label"]]: item["score"] for item in results[0]}


def extract_features(message: dict, prev_timestamp) -> np.ndarray:
    """
    Extract a (5,) feature vector from a single message.

    Args:
        message:        dict with keys 'message' (str) and 'timestamp' (datetime)
        prev_timestamp: datetime of the previous user message, or None if first

    Returns:
        np.ndarray of shape (5,) with layout:
            [negative_prob, neutral_prob, positive_prob, word_count, log1p_latency]
    """
    sentiment = get_sentiment(message["message"])

    word_count = len(message["message"].split())

    if prev_timestamp is None:
        latency_seconds = 0.0
    else:
        latency_seconds = (message["timestamp"] - prev_timestamp).total_seconds()

    features = np.zeros(5)
    features[NEG_PROB]    = sentiment["negative"]
    features[NEU_PROB]    = sentiment["neutral"]
    features[POS_PROB]    = sentiment["positive"]
    features[MSG_LEN]     = word_count
    features[LOG_LATENCY] = np.log1p(latency_seconds)

    return features
