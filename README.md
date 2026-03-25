# sentiment_anomaly_detection

## Overview

This system monitors a continuous stream of user conversations with ChatBot and detects anomalous shifts in user sentiment in real time. Each incoming user message is scored against that user's personal conversation history using a three-tier anomaly detector. When a sudden negative sentiment shift is detected, the alert is routed to the safety team for intervention. When a studden positive sentiment shift is detected, the alert is interpreted as potential breakthrough moments which is routed to the personalization/recommendation team to reinforce engagement. Anomalies that are statistically unusual but not driven by a clear sentiment dimension are routed to a human review queue.

---

## Architecture

```
conversations.json
       │
       ▼
  data_loader.py          Parse timestamps, merge per-user histories,
                          produce a single globally sorted message stream
       │
       ▼
    main.py               Iterate stream one message at a time.
                          ChatBot messages printed for context only.
       │
       ▼
feature_extraction.py     For each user message: run HuggingFace sentiment
                          model + compute word count + log-latency → (5,) feature vector
       │
       ▼
anomaly_detector.py       Compare feature vector against user's prior baseline
                          via three-tier detector. Detection always runs against
                          the prior baseline — state.update() is called after
                          detection, not before, so the current message is never
                          included in the baseline it is evaluated against.
       │
       ▼
 alert_emitter.py         Enrich raw alert with message metadata and determine
                          downstream routing
       │
       ├──► safety_team          (sudden_negative_shift)
       ├──► personalization_team (sudden_positive_shift)
       └──► review_queue         (atypical_message_pattern)
```

---

## Anomaly Detection Design

Detection operates in three tiers based on how many messages a user has sent. This tiered design exists because Mahalanobis distance requires a stable covariance matrix, which in turn requires sufficient message history. Z-score provides a statistically stable fallback for early conversations before the covariance matrix can be estimated.

### Tier 1 — Silent Accumulation (`message_count < 3`)
Not enough history to compute any meaningful baseline. The feature vector is appended to history and no alert is returned.

### Tier 2 — Univariate Z-score (`3 ≤ message_count < 10`)
Per-feature baseline is available but the covariance matrix is not yet stable. Z-scores are computed independently for `negative_prob` and `positive_prob` using sample standard deviation (`ddof=1`). If either exceeds `SENTIMENT_THRESHOLD = 2.0`, an alert is emitted with `severity: low`. If `std == 0` (all prior messages identical in sentiment), detection is skipped for that feature.

### Tier 3 — Mahalanobis Distance (`message_count ≥ 10`)
The full 5-dimensional covariance matrix is available. Mahalanobis distance is computed as:

```
d = sqrt( (x - μ)ᵀ · Σ⁻¹ · (x - μ) )
```

Where `x` is the current feature vector, `μ` is the running mean, and `Σ⁻¹` is the inverse of the running covariance matrix. Unlike Euclidean distance, Mahalanobis accounts for the scale and correlation between features.

Two separate thresholds apply:

- **`SENTIMENT_THRESHOLD = 2.0`** — used to classify `sudden_negative_shift` and `sudden_positive_shift`. Lower threshold reflects the higher operational stakes of sentiment-driven anomalies, which warrant earlier flagging.
- **`ATYPICAL_THRESHOLD = 3.5`** — used to classify `atypical_message_pattern` when no clear sentiment dimension is driving the anomaly. The higher threshold prevents borderline Mahalanobis distances from generating low-signal alerts.

A minimum absolute delta floor of **`SENTIMENT_MIN_DELTA = 0.15`** is applied in Tier 3 direction classification. This prevents misattribution when one sentiment dimension drops sharply while another rises modestly — for example, a `neg_delta` of `-0.23` and `pos_delta` of `+0.12` would trivially satisfy `pos_delta > neg_delta` but the positive rise is not meaningful. If neither sentiment dimension clears this floor, the alert falls through to `atypical_message_pattern`.

If the covariance matrix is singular (non-invertible), `numpy.linalg.LinAlgError` is caught, a warning is logged, and the detector falls back to Tier 2 univariate Z-score.

---

## Feature Vector

Each user message is represented as a 5-dimensional feature vector:

| Index | Feature | Why |
|-------|---------|-----|
| 0 | `negative_prob` | Primary anomaly signal — sudden spikes indicate distress |
| 1 | `neutral_prob` | Contributes to Mahalanobis covariance structure |
| 2 | `positive_prob` | Detects breakthrough moments and unusual positivity |
| 3 | `message_length` | Atypically long or short messages can signal behavioral change |
| 4 | `log1p_response_latency` | Response time patterns carry behavioral signal |

**On latency:** Raw latency is right-skewed and unbounded, making it unsuitable for direct use in an online setting where normalization statistics cannot be precomputed. `np.log1p()` compresses the long tail without requiring knowledge of the distribution in advance. It also handles zero latency gracefully since `log(1 + 0) = 0`.

**Sentiment model:** `cardiffnlp/twitter-roberta-base-sentiment` via HuggingFace Transformers. Loaded once at module level and reused across all messages.

---

## Clarifying Assumptions

- A user has a single `ConversationState` across all their conversations — multiple conversations are concatenated in timestamp order, reflecting the assumption that sentiment history is continuous across sessions
- ChatBot messages are excluded from detection — only user messages are scored and used to update state
- `SENTIMENT_THRESHOLD = 2.0` and `ATYPICAL_THRESHOLD = 3.5` are tunable starting points — production values should be calibrated against labeled data using precision/recall targets
- `SENTIMENT_MIN_DELTA = 0.15` is a tunable floor for sentiment direction classification
- The sentiment model was pretrained on Twitter data — domain shift from mental health conversations on a resilience platform is a known limitation
- Detection always runs against the prior baseline — `state.update()` is called after detection, not before

---

## Setup

```bash
pip install transformers torch numpy

python main.py                    # full interleaved stream
python main.py --user-id 782      # single user history
python main.py --full-text        # show full message text instead of preview
python main.py --user-id 782 --full-text
python main.py --conversation 65024
```

## Running Tests

```bash
pytest tests/test_detector.py -v -s
```
- **`-v`** — verbose mode, shows each test name individually with PASSED/FAILED
- **`-s`** — disables output capture so `print()` statements are visible in the terminal, useful for reading distances and scores during threshold tuning

The test suite covers all three detection tiers, edge cases (singular covariance, std == 0), and verifies that state updates happen after detection not before. All tests use synthetic feature vectors — no data files are loaded.

---

## Known Limitations

- **Domain shift:** Sentiment model was pretrained on Twitter data — fine-tuning on platform conversation data would improve precision in production
- **Dataset size:** 24 conversations is too small for stable covariance estimates in short conversations — production needs thousands of conversations to produce reliable per-user baselines
- **Cold-start problem:** Users who send fewer than 3 messages never enter detection mode. Could be addressed in production with a cold-start prior initialized from population-level sentiment distributions, allowing Tier 2 detection from the first message at the cost of personalization.
- **Simulated stream:** No real streaming infrastructure. A production system would use Kafka for ingestion and Faust or Flink for stream processing
- **False positive direction classification:** Mitigated with `SENTIMENT_MIN_DELTA` floor and separate `ATYPICAL_THRESHOLD`, but both values are heuristic and may need tuning per deployment
- **Singular covariance edge case:** If all prior messages in a conversation have identical feature values the covariance matrix is non-invertible. Handled by catching `numpy.linalg.LinAlgError` and falling back to Tier 2 with a logged warning

---

## Known Issues and Fixes

The Mahalanobis direction classifier initially misattributed anomaly type when one sentiment dimension dropped sharply while another rose modestly. A `neg_delta` of `-0.23` and `pos_delta` of `+0.12` incorrectly classified as `sudden_positive_shift` because `0.12 > -0.23` trivially — a positive number will always be greater than a negative one regardless of magnitude. Fixed by requiring a minimum absolute delta of `SENTIMENT_MIN_DELTA = 0.15` before classifying as a sentiment-driven shift. 
A second issue followed: once `SENTIMENT_MIN_DELTA` was applied, borderline anomalies collapsed to `atypical_message_pattern` too liberally, generating low-signal alerts for messages that were only marginally unusual. Fixed by raising the threshold for `atypical_message_pattern` to `ATYPICAL_THRESHOLD = 3.5`, reserving that label for genuinely unusual messages rather than borderline statistical deviations.

---

## Production Extensions

- **Fine-tune the sentiment model** on platform conversation data to reduce domain shift from the Twitter pretraining corpus
- **Real streaming infrastructure** with Kafka for ingestion and Faust or Flink for stateful stream processing
- **Feedback loop** where human reviewer confirmations and dismissals recalibrate thresholds over time, moving from heuristic to data-driven threshold selection
- **Cross-user cold-start prior** to enable detection from the first message for new users, initialized from population-level sentiment distributions and updated with per-user evidence
- **FastAPI endpoint** wrapping the alert emitter, accepting incoming messages via POST and returning alerts as JSON responses — enabling integration with existing platform infrastructure