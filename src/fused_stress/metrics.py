"""
metrics.py — Granular accuracy metrics, sparsity auditing, communication cost,
and wall-clock efficiency tracking for federated unlearning experiments.
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Sequence, Tuple

# ResNet18 / CNNCifar10 float32 parameter footprint (bytes per float = 4)
FULL_MODEL_PARAMS = 11_435_754
SPARSE_ADAPTER_PARAMS = 254_112


def compute_context_accuracy(r_acc: float, f_acc: float) -> float:
    """
    Context Accuracy (C-Acc) balances knowledge retention and erasure quality:
        C-Acc = 0.5 * (R-Acc + (1.0 - F-Acc))
    Higher is better; reaches 1.0 when retained data has 100% accuracy and
    forgotten data has 0% accuracy.
    """
    return 0.5 * (float(r_acc) + (1.0 - float(f_acc)))


def compute_granular_accuracies(
    args: Any,
    raw_eval_history: Sequence[Sequence[Any]],
) -> Tuple[float, float, float]:
    """
    Extract (F-Acc, R-Acc, C-Acc) from the final epoch of the raw evaluation
    history emitted by the upstream FUSED baseline.

    Row schemas:
      - client mode: [epoch, client_id, class_id, label_num, acc, loss] -> acc at index 4
      - class  mode: [epoch, client_id, class_id, acc, loss]            -> acc at index 3
    """
    if not raw_eval_history:
        return 0.0, 0.0, 0.0

    last_epoch = max(row[0] for row in raw_eval_history)
    final_rows = [row for row in raw_eval_history if row[0] == last_epoch]

    forget_accs = []
    remain_accs = []
    paradigm = getattr(args, "forget_paradigm", "class")

    for row in final_rows:
        if paradigm == "client":
            client_id = row[1]
            acc = float(row[4])
            if client_id in args.forget_client_idx:
                forget_accs.append(acc)
            else:
                remain_accs.append(acc)
        elif paradigm == "class":
            class_id = row[2]
            acc = float(row[3])
            if class_id in args.forget_class_idx:
                forget_accs.append(acc)
            else:
                remain_accs.append(acc)
        else:
            raise ValueError(f"Unsupported forget_paradigm: {paradigm!r}")

    f_acc = float(sum(forget_accs) / len(forget_accs)) if forget_accs else 0.0
    r_acc = float(sum(remain_accs) / len(remain_accs)) if remain_accs else 0.0
    c_acc = compute_context_accuracy(r_acc, f_acc)
    return f_acc, r_acc, c_acc


def estimate_comm_volume_mb(
    if_retrain: bool,
    rounds: int,
    full_params: int = FULL_MODEL_PARAMS,
    adapter_params: int = SPARSE_ADAPTER_PARAMS,
) -> float:
    """Estimate communication volume (MB, float32) over the given FL rounds."""
    params = full_params if if_retrain else adapter_params
    return float((params * 4 * int(rounds)) / (1024 * 1024))


def verify_sparsity(model: Any, eps: float = 1e-9) -> float:
    """Audit realized non-zero density of trainable LoRA/FUSED adapter weights."""
    total = 0
    nonzero = 0
    for name, param in model.named_parameters():
        if ("lora_A" in name or "lora_B" in name) and param.requires_grad:
            total += param.numel()
            nonzero += int((param.abs() > eps).sum().item())
    density = nonzero / max(total, 1)
    print(f"  [MASK AUDIT] Realized adapter density={density:.2%} ({nonzero}/{total} params)")
    return density


class EfficiencyTracker:
    """Wall-clock timer for compute duration measurement."""

    def __init__(self) -> None:
        self._start: float | None = None

    def start(self) -> None:
        self._start = time.perf_counter()

    def stop(self) -> float:
        if self._start is None:
            return 0.0
        elapsed = time.perf_counter() - self._start
        self._start = None
        return elapsed
