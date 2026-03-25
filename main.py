import time
import argparse
from data_loader import load_messages
from conversation_state import ConversationState
from feature_extraction import extract_features
from anomaly_detector import detect
from alert_emitter import emit_alert, format_alert_for_terminal


def main():
    parser = argparse.ArgumentParser(description="ChatBot anomaly detection pipeline")
    parser.add_argument("--user-id", type=int, default=None,
                    help="Filter stream to a single user ID (e.g. --user-id 782)")
    parser.add_argument("--conversation-id", type=int, default=None,
                    help="Filter stream to a single conversation ID (e.g. --conversation-id 98696)")
    parser.add_argument("--full-text", action="store_true",
                    help="Print full message text instead of 60-char preview")
    args = parser.parse_args()

    messages = load_messages("data/conversations.json")

    # If filtering to a single user, keep only that user's messages and
    # ChatBot replies within the same conversation
    if args.user_id is not None:
        #get all conversation id tags associated with this user
        user_conv_ids = {
            m["ref_conversation_id"]
            for m in messages
            if m["ref_user_id"] == args.user_id
        }
        #get all messages associated with the user's conversations
        messages = [
            m for m in messages
            if m["ref_user_id"] == args.user_id
            or (m["screen_name"] == "ChatBot" and m["ref_conversation_id"] in user_conv_ids)
        ]
        print(f"Filtering stream to user_id={args.user_id} ({len(messages)} messages)\n")

    # If filtering to a single conversation, keep only messages from that conversation
    if args.conversation_id is not None:
        messages = [
            m for m in messages
            if m["ref_conversation_id"] == args.conversation_id
        ]
        print(f"Filtering stream to conversation_id={args.conversation_id} ({len(messages)} messages)\n")


    user_states: dict = {}

    total_messages = 0
    total_user_messages = 0
    total_alerts = 0

    for message in messages:
        total_messages += 1
        ts = message["timestamp"].strftime("%Y-%m-%d %H:%M")

        # ------------------------------------------------------------------
        # ChatBot message — print for context, skip detection
        # ------------------------------------------------------------------
        if message["screen_name"] == "ChatBot":
            bot_text = message["message"] if args.full_text else message["message"][:60] + ("..." if len(message["message"]) > 60 else "")
            print(f"[{ts}] BOT: {bot_text}")
            time.sleep(0.1)
            continue

        # ------------------------------------------------------------------
        # User message — run full pipeline
        # ------------------------------------------------------------------
        total_user_messages += 1
        user_id = message["ref_user_id"]

        if user_id not in user_states:        #if this is the first time we are seeing a user_id
            user_states[user_id] = ConversationState(
                conversation_id=message["ref_conversation_id"],
                user_id=user_id,
            )

        state = user_states[user_id]          #grab the current user state
        feature_vector = extract_features(message, state.prev_timestamp)

        alert = detect(state, feature_vector)

        neg = feature_vector[0]
        neu = feature_vector[1]
        pos = feature_vector[2]
        user_text = message["message"] if args.full_text else message["message"][:60] + ("..." if len(message["message"]) > 60 else "")
        print(f"[{ts}] USER ({message['screen_name']}): {user_text} | neg: {neg:.2f} neu: {neu:.2f} pos: {pos:.2f}")

        if alert is not None:
            total_alerts += 1
            enriched = emit_alert(alert, message, state)
            print(format_alert_for_terminal(enriched))

        state.update(feature_vector)
        state.prev_timestamp = message["timestamp"]

        time.sleep(0.1)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STREAM COMPLETE")
    print(f"  total messages processed : {total_messages}")
    print(f"  user messages processed  : {total_user_messages}")
    print(f"  alerts fired             : {total_alerts}")
    print("=" * 70)


if __name__ == "__main__":
    main()