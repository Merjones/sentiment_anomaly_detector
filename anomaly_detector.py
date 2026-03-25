import logging
import numpy as np
from conversation_state import ConversationState, NEG_PROB, POS_PROB


logger = logging.getLogger(__name__)


def detect(state: ConversationState, x: np.ndarray, threshold: float = 2.0):
    """
    Run anomaly detection on a single feature vector against the user's history.

    Args:
        state:     ConversationState for the user sending this message
        x:         feature vector of shape (5,) for the current message
        threshold: z-score / Mahalanobis threshold (default 2.0)

    Returns:
        Alert dict if anomaly detected, None otherwise.
    """

    # ------------------------------------------------------------------
    # Tier 1 — Silent accumulation: not enough history for any alert
    # ------------------------------------------------------------------
    if state.message_count < 3:
        return None

    # ------------------------------------------------------------------
    # Tier 3 — Mahalanobis distance (>= 10 messages, cov available)
    # ------------------------------------------------------------------
    if state.message_count >= 10 and state.running_cov is not None:
        try:
            inv_cov = np.linalg.inv(state.running_cov)
            diff = x - state.running_mean               #how far the message is from the mean
            d = float(np.sqrt(diff @ inv_cov @ diff))

            if d <= threshold:
                return None

            neg_delta = float(x[NEG_PROB] - state.running_mean[NEG_PROB])
            pos_delta = float(x[POS_PROB] - state.running_mean[POS_PROB])

            # Require a meaningful absolute shift (>= 0.15) in the sentiment
            # dimension to classify as a sentiment anomaly. Without this floor,
            # a small positive delta can win over a large negative delta simply
            # because a positive number is always greater than a negative one.
            SENTIMENT_MIN_DELTA = 0.15
            if neg_delta >= SENTIMENT_MIN_DELTA and neg_delta > pos_delta:
                anomaly_type = "sudden_negative_shift"
            elif pos_delta >= SENTIMENT_MIN_DELTA and pos_delta > neg_delta:
                anomaly_type = "sudden_positive_shift"
            elif d > 3.5:
                # Only fire atypical_message_pattern for strong anomalies
                # to reduce noise from borderline statistical deviations
                anomaly_type = "atypical_message_pattern"
            else:
                return None

            return _build_alert(
                anomaly_type=anomaly_type,
                detection_method="mahalanobis_distance",
                severity="high",
                mahalanobis_distance=d,
                z_score_negative=None,
                z_score_positive=None,
                x=x,
                state=state,
            )

        except np.linalg.LinAlgError:
            logger.warning("Covariance matrix is singular for user %s — falling back to univariate z-score.",state.user_id,) # Fall through to Tier 2

    # ------------------------------------------------------------------
    # Tier 2 — Univariate Z-score (3 <= message_count < 10, or fallback)
    # ------------------------------------------------------------------
    history = np.array(state.feature_history)

    mu_neg = float(np.mean(history[:, NEG_PROB]))
    mu_pos = float(np.mean(history[:, POS_PROB]))
    std_neg = float(np.std(history[:, NEG_PROB], ddof=1)) #ddof 1 for sample STD
    std_pos = float(np.std(history[:, POS_PROB], ddof=1))

    z_neg = (float(x[NEG_PROB]) - mu_neg) / std_neg if std_neg > 0 else None
    z_pos = (float(x[POS_PROB]) - mu_pos) / std_pos if std_pos > 0 else None

    neg_delta = float(x[NEG_PROB] - mu_neg)
    pos_delta = float(x[POS_PROB] - mu_pos)

    SENTIMENT_MIN_DELTA = 0.15

    if z_neg is not None and z_neg > threshold and neg_delta >= SENTIMENT_MIN_DELTA:
        return _build_alert(
            anomaly_type="sudden_negative_shift",
            detection_method="univariate_zscore",
            severity="low",
            mahalanobis_distance=None,
            z_score_negative=z_neg,
            z_score_positive=z_pos,
            x=x,
            state=state,
        )

    if z_pos is not None and z_pos > threshold and pos_delta >= SENTIMENT_MIN_DELTA:
        return _build_alert(
            anomaly_type="sudden_positive_shift",
            detection_method="univariate_zscore",
            severity="low",
            mahalanobis_distance=None,
            z_score_negative=z_neg,
            z_score_positive=z_pos,
            x=x,
            state=state,
        )

    return None


def _build_alert(anomaly_type: str, detection_method: str,
    severity: str,mahalanobis_distance,z_score_negative, z_score_positive,
    x: np.ndarray,state: ConversationState) -> dict:
    def _r(v):
        return round(v, 4) if v is not None else None

    return {
        "anomaly_type":         anomaly_type,
        "detection_method":     detection_method,
        "severity":             severity,
        "mahalanobis_distance": _r(mahalanobis_distance),
        "z_score_negative":     _r(z_score_negative),
        "z_score_positive":     _r(z_score_positive),
        "current_negative_prob":  _r(float(x[NEG_PROB])),
        "current_positive_prob":  _r(float(x[POS_PROB])),
        "prior_mean_negative":    _r(float(state.running_mean[NEG_PROB])),
        "prior_mean_positive":    _r(float(state.running_mean[POS_PROB])),
        "negative_delta":         _r(float(x[NEG_PROB] - state.running_mean[NEG_PROB])),
        "positive_delta":         _r(float(x[POS_PROB] - state.running_mean[POS_PROB])),
    }