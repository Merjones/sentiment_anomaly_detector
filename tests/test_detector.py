import numpy as np
import pytest

from conversation_state import ConversationState
from anomaly_detector import detect

# ---------------------------------------------------------------------------
# Feature vector layout:
#   [negative_prob, neutral_prob, positive_prob, message_length, log1p_latency]
# ---------------------------------------------------------------------------
NEUTRAL  = np.array([0.05, 0.90, 0.05, 10.0, 1.0])
HIGH_NEG = np.array([0.92, 0.05, 0.03, 10.0, 1.0])
HIGH_POS = np.array([0.03, 0.05, 0.92, 10.0, 1.0])


def fresh_state():
    return ConversationState(conversation_id=1, user_id=999)


# ---------------------------------------------------------------------------
# Test 1 — Tier 1 silent accumulation
# ---------------------------------------------------------------------------
def test_tier1_silent_accumulation():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(2):
        fv = HIGH_NEG + np.random.normal(0, 0.01, 5)
        alert = detect(state, fv)
        state.update(fv)

    print(f"\n  message_count: {state.message_count}")
    print("  Tier 1 should be silent — no alert regardless of input")
    assert alert is None, "Expected None in Tier 1 silent accumulation"


# ---------------------------------------------------------------------------
# Test 2 — Tier 2 negative shift
# ---------------------------------------------------------------------------
def test_tier2_negative_shift():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(5):
        fv = NEUTRAL + np.random.normal(0, 0.01, 5)
        state.update(fv)

    print(f"\n  running_mean after baseline: {np.round(state.running_mean, 4)}")
    print(f"  message_count: {state.message_count}")

    x = HIGH_NEG.copy()
    alert = detect(state, x)

    print(f"  alert: {alert}")
    assert alert is not None, "Expected alert for sudden negative shift in Tier 2"
    assert alert["anomaly_type"] == "sudden_negative_shift"
    assert alert["detection_method"] == "univariate_zscore"
    assert alert["severity"] == "low"
    print(f"  z_score_negative: {alert['z_score_negative']}")


# ---------------------------------------------------------------------------
# Test 3 — Tier 2 positive shift
# ---------------------------------------------------------------------------
def test_tier2_positive_shift():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(5):
        fv = HIGH_NEG + np.random.normal(0, 0.01, 5)
        state.update(fv)

    print(f"\n  running_mean after high-negative baseline: {np.round(state.running_mean, 4)}")
    print(f"  message_count: {state.message_count}")

    x = HIGH_POS.copy()
    alert = detect(state, x)

    print(f"  alert: {alert}")
    assert alert is not None, "Expected alert for sudden positive shift in Tier 2"
    assert alert["anomaly_type"] == "sudden_positive_shift"
    assert alert["detection_method"] == "univariate_zscore"


# ---------------------------------------------------------------------------
# Test 4 — Tier 2 no alert on stable conversation
# ---------------------------------------------------------------------------
def test_tier2_no_alert_stable():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(6):
        fv = NEUTRAL + np.random.normal(0, 0.01, 5)
        state.update(fv)

    x = NEUTRAL + np.random.normal(0, 0.01, 5)
    alert = detect(state, x)

    if alert is None:
        print("\n  No alert fired — stable conversation confirmed")
    else:
        print(f"\n  Unexpected alert: {alert}")

    assert alert is None, "Expected no alert on stable neutral conversation in Tier 2"


# ---------------------------------------------------------------------------
# Test 5 — Tier 3 negative shift
# ---------------------------------------------------------------------------
def test_tier3_negative_shift():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(10):
        fv = NEUTRAL + np.random.normal(0, 0.01, 5)
        state.update(fv)

    assert state.running_cov is not None, "Expected running_cov to be set at message_count >= 10"
    print(f"\n  message_count: {state.message_count}")
    print(f"  running_mean: {np.round(state.running_mean, 4)}")
    print(f"  running_cov diagonal: {np.round(np.diag(state.running_cov), 6)}")

    # Keep message_length at baseline so sentiment is the dominant driver
    x = HIGH_NEG.copy()
    alert = detect(state, x)

    print(f"  alert: {alert}")
    assert alert is not None, "Expected Tier 3 alert for sudden negative shift"
    assert alert["detection_method"] == "mahalanobis_distance"
    assert alert["anomaly_type"] == "sudden_negative_shift"
    assert alert["severity"] == "high"
    assert alert["z_score_negative"] is None, "z_score_negative should be None in Tier 3"
    print(f"  mahalanobis_distance: {alert['mahalanobis_distance']}")


# ---------------------------------------------------------------------------
# Test 6 — Tier 3 positive shift
# ---------------------------------------------------------------------------
def test_tier3_positive_shift():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(10):
        fv = HIGH_NEG + np.random.normal(0, 0.01, 5)
        state.update(fv)

    assert state.running_cov is not None, "Expected running_cov to be set at message_count >= 10"
    print(f"\n  running_mean after high-negative baseline: {np.round(state.running_mean, 4)}")

    x = HIGH_POS.copy()
    alert = detect(state, x)

    print(f"  alert: {alert}")
    assert alert is not None, "Expected Tier 3 alert for sudden positive shift"
    assert alert["anomaly_type"] == "sudden_positive_shift"
    assert alert["detection_method"] == "mahalanobis_distance"


# ---------------------------------------------------------------------------
# Test 7 — Tier 3 no alert on stable conversation
# ---------------------------------------------------------------------------
def test_tier3_no_alert_stable():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(12):
        fv = NEUTRAL + np.random.normal(0, 0.01, 5)
        state.update(fv)

    x = NEUTRAL + np.random.normal(0, 0.01, 5)

    # Compute and print mahalanobis distance manually for threshold tuning visibility
    try:
        import numpy.linalg as la
        inv_cov = la.inv(state.running_cov)
        diff = x - state.running_mean
        d = float(np.sqrt(diff @ inv_cov @ diff))
        print(f"\n  mahalanobis_distance (no alert expected): {round(d, 4)}")
    except Exception as e:
        print(f"\n  Could not compute distance manually: {e}")

    alert = detect(state, x)
    if alert is None:
        print("  No alert fired — stable Tier 3 conversation confirmed")
    else:
        print(f"  Unexpected alert: {alert}")

    assert alert is None, "Expected no alert on stable neutral conversation in Tier 3"


# ---------------------------------------------------------------------------
# Test 8 — Singular covariance fallback
# ---------------------------------------------------------------------------
def test_singular_covariance_fallback():
    state = fresh_state()

    # Identical vectors guarantee a singular covariance matrix
    identical = np.array([0.05, 0.90, 0.05, 10.0, 1.0])
    for _ in range(10):
        state.update(identical.copy())

    print(f"\n  message_count: {state.message_count}")
    print("  All vectors identical — covariance matrix is singular")
    print("  Expecting fallback to Tier 2 univariate z-score")

    x = HIGH_NEG.copy()
    try:
        alert = detect(state, x)
        print(f"  Result: {alert}")
        print("  System did not crash — singular fallback handled gracefully")
    except Exception as e:
        pytest.fail(f"System crashed on singular covariance: {e}")


# ---------------------------------------------------------------------------
# Test 9 — State updates after detection, not before
# ---------------------------------------------------------------------------
def test_state_updates_after_detection():
    np.random.seed(42)
    state = fresh_state()

    for _ in range(5):
        fv = NEUTRAL + np.random.normal(0, 0.01, 5)
        state.update(fv)

    mean_neg_before = float(state.running_mean[0])
    print(f"\n  running_mean[neg] before detection: {round(mean_neg_before, 4)}")

    x = HIGH_NEG.copy()
    alert = detect(state, x)

    print(f"  alert prior_mean_negative: {alert['prior_mean_negative'] if alert else 'no alert'}")
    assert alert is not None, "Expected an alert"
    assert alert["prior_mean_negative"] == round(mean_neg_before, 4), \
        "Alert's prior_mean_negative should match mean before state update"

    # Now update state and confirm mean shifted
    state.update(x)
    mean_neg_after = float(state.running_mean[0])
    print(f"  running_mean[neg] after state.update(): {round(mean_neg_after, 4)}")
    assert mean_neg_after > mean_neg_before, \
        "running_mean[neg] should increase after updating with a high-negative vector"
    print("  State correctly updated after detection")


# ---------------------------------------------------------------------------
# Test 10 — Tier 2 std == 0 guard
# ---------------------------------------------------------------------------
def test_tier2_std_zero_guard():
    state = fresh_state()

    # Identical vectors — std will be zero
    identical = np.array([0.05, 0.90, 0.05, 10.0, 1.0])
    for _ in range(5):
        state.update(identical.copy())

    print(f"\n  message_count: {state.message_count}")
    print("  All baseline vectors identical — std == 0 for all features")
    print("  Expecting system to skip detection gracefully (not crash)")

    x = HIGH_NEG.copy()
    try:
        alert = detect(state, x)
        print(f"  Result: {alert}")
        print("  std == 0 guard validated — no crash")
    except Exception as e:
        pytest.fail(f"System crashed on std == 0: {e}")