import numpy as np


# Feature vector indices
NEG_PROB = 0
NEU_PROB = 1
POS_PROB = 2
MSG_LEN = 3
LOG_LATENCY = 4


class ConversationState:
    """Maintains per-user state for the anomaly detection pipeline."""
    def __init__(self, conversation_id: int, user_id: int):
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.message_count: int = 0
        self.feature_history: list[np.ndarray] = []  # each entry shape (5,)
        self.running_mean: np.ndarray = np.zeros(5)
        self.running_cov = None
        self.prev_timestamp = None  # timestamp of this user's last message

    def update(self, feature_vector: np.ndarray) -> None:
        """Append feature_vector and recompute running statistics."""
        self.feature_history.append(feature_vector)
        self.message_count += 1
        self.running_mean = np.mean(self.feature_history, axis=0)
        if self.message_count >= 10:
            self.running_cov = np.cov(np.array(self.feature_history), rowvar=False)
