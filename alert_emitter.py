from datetime import datetime
from conversation_state import ConversationState


_ROUTING = {
    "sudden_negative_shift":   "safety_team",
    "sudden_positive_shift":   "personalization_team",
    "atypical_message_pattern": "review_queue",
}


def emit_alert(alert: dict, message: dict, state: ConversationState) -> dict:
    """
    Enrich a raw detector alert with message metadata and routing.

    Args:
        alert:   raw dict returned by detect()
        message: current message dict from the stream
        state:   ConversationState for this user

    Returns:
        Final alert dict merging detector fields with metadata.
    """
    enriched = dict(alert)  # preserve all detector fields
    enriched.update({
        "conversation_id":           message["ref_conversation_id"],
        "user_id":                   message["ref_user_id"],
        "screen_name":               message["screen_name"],
        "timestamp":                 message["timestamp"].isoformat(),
        "message_text":              message["message"],
        "message_count_at_detection": state.message_count,
        "downstream_routing":        _ROUTING.get(alert["anomaly_type"], "review_queue"),
    })
    return enriched


def format_alert_for_terminal(alert: dict) -> str:
    """
    Return a formatted multi-line string for printing an alert to the terminal.
    """
    sep = "=" * 70
    msg_preview = alert["message_text"][:80] + ("..." if len(alert["message_text"]) > 80 else "")

    if alert["detection_method"] == "mahalanobis_distance":
        score_line = f"  mahalanobis_distance : {alert['mahalanobis_distance']}"
    else:
        score_line = f"  z_score_negative     : {alert['z_score_negative']}"

    lines = [
        sep,
        "⚠️  ANOMALY DETECTED",
        sep,
        f"  timestamp            : {alert['timestamp']}",
        f"  user_id              : {alert['user_id']}",
        f"  screen_name          : {alert['screen_name']}",
        f"  anomaly_type         : {alert['anomaly_type']}",
        f"  detection_method     : {alert['detection_method']}",
        f"  severity             : {alert['severity']}",
        f"  downstream_routing   : {alert['downstream_routing']}",
        score_line,
        f"  neg_prob (current)   : {alert['current_negative_prob']}  (running_mean: {alert['prior_mean_negative']})",
        f"  pos_prob (current)   : {alert['current_positive_prob']}  (running_mean: {alert['prior_mean_positive']})",
        f"  message              : \"{msg_preview}\"",
        sep,
    ]
    return "\n".join(lines)


if __name__ == "__main__":

    sample_alert = {
        "anomaly_type":          "sudden_negative_shift",
        "detection_method":      "mahalanobis_distance",
        "severity":              "high",
        "mahalanobis_distance":  8.4321,
        "z_score_negative":      None,
        "z_score_positive":      None,
        "current_negative_prob": 0.9102,
        "current_positive_prob": 0.0312,
        "prior_mean_negative":   0.0521,
        "prior_mean_positive":   0.8801,
        "negative_delta":        0.8581,
        "positive_delta":        -0.8489,
    }

    sample_message = {
        "ref_conversation_id": 98696,
        "ref_user_id":         782,
        "screen_name":         "ChattyPenguin",
        "timestamp":           datetime(2023, 10, 2, 11, 25, 0),
        "message":             "Well, I had a fall last week, and it shook me up. I remember back in the day, I slipped in the kitchen while baking.",
    }

    state = ConversationState(conversation_id=98696, user_id=782)
    state.message_count = 12  # simulate mid-stream state

    enriched = emit_alert(sample_alert, sample_message, state)
    print(format_alert_for_terminal(enriched))