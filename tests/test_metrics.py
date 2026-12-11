from types import SimpleNamespace

import pytest

from fused_stress.metrics import (
    EfficiencyTracker,
    compute_context_accuracy,
    compute_granular_accuracies,
    estimate_comm_volume_mb,
)


def test_context_accuracy_bounds():
    assert compute_context_accuracy(1.0, 0.0) == pytest.approx(1.0)
    assert compute_context_accuracy(0.0, 1.0) == pytest.approx(0.0)
    assert compute_context_accuracy(0.629, 0.132) == pytest.approx(0.7485)


def test_compute_granular_accuracies_class_mode():
    args = SimpleNamespace(forget_paradigm="class", forget_class_idx=[0])
    # [epoch, client_id, class_id, acc, loss]
    history = [
        [0, 0, 0, 0.50, 1.2],
        [0, 0, 1, 0.40, 1.3],
        [1, 0, 0, 0.10, 2.0],
        [1, 0, 1, 0.70, 0.8],
        [1, 0, 2, 0.90, 0.4],
    ]
    f_acc, r_acc, c_acc = compute_granular_accuracies(args, history)
    assert f_acc == pytest.approx(0.10)
    assert r_acc == pytest.approx(0.80)
    assert c_acc == pytest.approx(0.85)


def test_compute_granular_accuracies_client_mode():
    args = SimpleNamespace(forget_paradigm="client", forget_client_idx=[0])
    # [epoch, client_id, class_id, label_num, acc, loss]
    history = [
        [2, 0, 0, 50, 0.20, 1.5],
        [2, 1, 0, 50, 0.60, 0.9],
        [2, 2, 1, 50, 0.80, 0.5],
    ]
    f_acc, r_acc, c_acc = compute_granular_accuracies(args, history)
    assert f_acc == pytest.approx(0.20)
    assert r_acc == pytest.approx(0.70)
    assert c_acc == pytest.approx(0.75)


def test_compute_granular_accuracies_empty():
    args = SimpleNamespace(forget_paradigm="class", forget_class_idx=[0])
    assert compute_granular_accuracies(args, []) == (0.0, 0.0, 0.0)


def test_comm_volume_ratio():
    fused_mb = estimate_comm_volume_mb(if_retrain=False, rounds=25)
    retrain_mb = estimate_comm_volume_mb(if_retrain=True, rounds=25)
    assert fused_mb == pytest.approx(24.234008789, rel=1e-4)
    assert retrain_mb / fused_mb > 40.0


def test_efficiency_tracker():
    tracker = EfficiencyTracker()
    assert tracker.stop() == 0.0
    tracker.start()
    elapsed = tracker.stop()
    assert elapsed >= 0.0
    assert tracker.stop() == 0.0
