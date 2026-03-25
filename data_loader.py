import json
from datetime import datetime, timezone
from collections import defaultdict


def load_messages(filepath: str) -> list[dict]:
    """
    Load conversations.json and return a globally sorted list of messages.

    Each returned message dict contains:
        message         (str)
        screen_name     (str)
        ref_user_id     (int)
        ref_conversation_id (int)
        timestamp       (datetime, UTC-aware)
    """
    with open(filepath, "r", encoding="utf-8") as f:
        conversations = json.load(f)

    # Group messages by user_id so multiple conversations are merged
    user_messages: dict[int, list[dict]] = defaultdict(list)

    for convo in conversations:
        for msg in convo["messages_list"]:
            user_messages[msg["ref_user_id"]].append({
                "message": msg["message"],
                "screen_name": msg["screen_name"],
                "ref_user_id": msg["ref_user_id"],
                "ref_conversation_id": msg["ref_conversation_id"],
                "timestamp": datetime.fromisoformat(
                    msg["transaction_datetime_utc"].replace("Z", "+00:00")
                ),
            })

    # Sort each user's history by timestamp, then flatten into a global stream
    all_messages: list[dict] = []
    for messages in user_messages.values():
        # messages.sort(key=lambda m: m["timestamp"]) ##redundant if sorting at the end 
        all_messages.extend(messages)

    all_messages.sort(key=lambda m: m["timestamp"])
    return all_messages