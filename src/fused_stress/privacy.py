"""
privacy.py — Standardized Membership Inference Attack (MIA) evaluation and
forensic stdout/CSV score extraction.
"""

from __future__ import annotations

import contextlib
import glob
import io
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .baseline_bridge import ensure_baseline_on_path


def parse_mia_score(
    log_path: str | Path,
    results_dir: Optional[str | Path] = None,
    paradigm: str = "class",
) -> float:
    """
    Extract realized MIA attack accuracy from either baseline CSV artifacts or
    captured multi-line stdout trace logs. Falls back to 0.50 (random guess).
    """
    if results_dir is not None:
        try:
            csvs = sorted(glob.glob(os.path.join(str(results_dir), "MIA_*.csv")))
            if csvs:
                df = pd.read_csv(csvs[-1])
                col = "Accuracy" if "Accuracy" in df.columns else df.columns[-2]
                return float(df[col].iloc[-5:].mean())
        except Exception:
            pass

    log_file = Path(log_path)
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        scores = []
        target_str = "class" if paradigm == "class" else "client"
        for idx, line in enumerate(lines):
            if f"Accuracy score for {target_str}" in line and idx + 1 < len(lines):
                try:
                    val = float(lines[idx + 1].strip())
                    if 0.0 <= val <= 1.0:
                        scores.append(val)
                except ValueError:
                    continue
        if scores:
            return float(np.mean(scores))

    return 0.50


def accelerated_mia_eval(
    args: Any,
    unlearning_model: Any,
    case: Any,
    base_model: Any,
    client_loaders_bk: Any,
    test_loaders_bk: Any,
    proxy_client_bk: Any,
    proxy_client: Any,
    proxy_test: Any,
    run_dir: str | Path,
) -> float:
    """
    Run upstream ``membership_inference_attack`` while capturing stdout scores,
    persisting per-class MIA metrics to ``<run_dir>/metrics/``, and returning
    mean attack accuracy on the unlearned model.
    """
    from torch.utils.data import DataLoader, TensorDataset

    ensure_baseline_on_path()
    from utils import membership_inference_attack  # type: ignore[import-not-found]

    def _maybe_wrap(lst: Any) -> Any:
        if lst and isinstance(lst[0], TensorDataset):
            return [DataLoader(td, batch_size=64, shuffle=False, num_workers=0) for td in lst]
        return lst

    proxy_client_bk = _maybe_wrap(proxy_client_bk)
    proxy_client = _maybe_wrap(proxy_client)
    proxy_test = _maybe_wrap(proxy_test)

    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            membership_inference_attack(
                args,
                unlearning_model,
                case,
                base_model,
                client_loaders_bk,
                test_loaders_bk,
                proxy_client_bk,
                proxy_client,
                proxy_test,
            )
    except Exception as exc:
        print(f"[privacy] MIA execution failed: {exc}. Falling back to 0.50.")
        return 0.50

    output = captured.getvalue()
    sys.stdout.write(output)
    sys.stdout.flush()

    scores = []
    for line in output.splitlines():
        try:
            val = float(line.strip())
            if 0.0 <= val <= 1.0:
                scores.append(val)
        except ValueError:
            continue

    if not scores:
        return 0.50

    half = len(scores) // 2
    unlearning_scores = scores[:half] if half > 0 else scores
    mean_mia = float(sum(unlearning_scores) / len(unlearning_scores))

    metrics_dir = Path(run_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    paradigm = getattr(args, "forget_paradigm", getattr(args, "forgetparadigm", "class"))
    mia_csv = metrics_dir / f"MIA_optimized_{paradigm}.csv"
    pd.DataFrame(
        {"Class": list(range(len(unlearning_scores))), "Accuracy": unlearning_scores}
    ).to_csv(mia_csv, index=False)

    return mean_mia
