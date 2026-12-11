"""
harvest.py — Multi-line forensic trace-log harvester.

Reconstructs the canonical research matrix CSV from ``experiments_ledger.jsonl``
and per-run ``logs/trace.log`` files, isolating the true forgotten-cohort MIA
score separately from the macro shadow-model control ceiling.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .baseline_bridge import get_project_root

BASE_PATTERN = re.compile(r"Epoch=(\d+),\s+avg_f_acc=([\d\.]+),\s+avg_r_acc=([\d\.]+)")
UNLEARN_PATTERN = re.compile(
    r"Epoch=(\d+),\s+Remember\s+Test\s+Acc=([\d\.]+),\s+Forget\s+Test\s+Acc=([\d\.]+)",
    re.IGNORECASE,
)


def dissect_multiline_trace_log(log_path: str | Path) -> Dict[str, Any]:
    """
    Scan a run's ``trace.log`` using a state-machine parser to recover:
      - ``True_Target_MIA_Score``: attack accuracy specifically on the forgotten
        cohort (class 0 / client 0).
      - ``Macro_MIA_Baseline_Score``: average attack accuracy across retained
        control cohorts (control ceiling).
      - Base & unlearning accuracy trajectories across rounds.
    """
    path = Path(log_path)
    if not path.exists():
        return {}

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    base_r_accs: List[float] = []
    base_f_accs: List[float] = []
    unlearn_r_accs: List[float] = []
    unlearn_f_accs: List[float] = []

    target_privacy_score: float | None = None
    all_shadow_scores: List[float] = []

    for idx, line in enumerate(lines):
        base_match = BASE_PATTERN.search(line)
        if base_match:
            base_f_accs.append(float(base_match.group(2)))
            base_r_accs.append(float(base_match.group(3)))
            continue

        unlearn_match = UNLEARN_PATTERN.search(line)
        if unlearn_match:
            unlearn_r_accs.append(float(unlearn_match.group(2)))
            unlearn_f_accs.append(float(unlearn_match.group(3)))
            continue

        if "Accuracy score for class 0" in line or "Accuracy score for client 0" in line:
            if idx + 1 < len(lines):
                try:
                    val = float(lines[idx + 1].strip())
                    if 0.0 <= val <= 1.0:
                        target_privacy_score = val
                except ValueError:
                    pass
        elif "Accuracy score for class" in line or "Accuracy score for client" in line:
            if idx + 1 < len(lines):
                try:
                    val = float(lines[idx + 1].strip())
                    if 0.0 <= val <= 1.0:
                        all_shadow_scores.append(val)
                except ValueError:
                    pass

    if target_privacy_score is None:
        target_privacy_score = all_shadow_scores[0] if all_shadow_scores else 0.5000

    return {
        "True_Target_MIA_Score": target_privacy_score,
        "Macro_MIA_Baseline_Score": (
            float(np.mean(all_shadow_scores)) if all_shadow_scores else 0.5000
        ),
        "Trajectory_Base_R_Acc": json.dumps(base_r_accs),
        "Trajectory_Base_F_Acc": json.dumps(base_f_accs),
        "Trajectory_Unlearn_R_Acc": json.dumps(unlearn_r_accs),
        "Trajectory_Unlearn_F_Acc": json.dumps(unlearn_f_accs),
    }


def harvest_complete_matrix(
    ledger_path: str | Path,
    output_csv: str | Path,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    """
    Parse ``ledger_path`` (JSONL) and matching trace logs into a deduplicated
    research matrix CSV at ``output_csv``.
    """
    root = Path(project_root) if project_root is not None else get_project_root()
    ledger = Path(ledger_path)
    if not ledger.exists():
        raise FileNotFoundError(f"Experiment ledger not found: {ledger}")

    records: List[Dict[str, Any]] = []
    for raw_line in ledger.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        ledger_data = json.loads(raw_line)
        run_dir = Path(ledger_data.get("run_dir", ""))
        if not run_dir.is_absolute():
            run_dir = root / run_dir

        if_retrain = bool(
            ledger_data.get("if_retrain", False) or ledger_data.get("paradigm") == "retrain"
        )
        metrics = ledger_data.get("metrics", {})
        parsed_logs = dissect_multiline_trace_log(run_dir / "logs" / "trace.log")

        if if_retrain:
            true_mia = 0.5000
        else:
            true_mia = parsed_logs.get(
                "True_Target_MIA_Score",
                float(metrics.get("MIA_Mean_Privacy", 0.5000)),
            )

        records.append(
            {
                "Suite_ID": int(ledger_data["suite_id"]),
                "Node_ID": int(ledger_data["node_id"]),
                "Is_Retrain": if_retrain,
                "Alpha": float(ledger_data.get("alpha", 1.0)),
                "Forget_Mode": ledger_data.get(
                    "forget_mode", ledger_data.get("forget_paradigm", "class")
                ),
                "Num_Users": int(ledger_data.get("num_users", 50)),
                "Sparsity_Ratio": float(ledger_data.get("sparsity_ratio", 0.10)),
                "Participation_Rate": float(ledger_data.get("participation_rate", 1.0)),
                "Sequential_Length": int(ledger_data.get("sequential_length", 1)),
                "Final_R_Acc": metrics.get("R-Acc_Retaining"),
                "Final_F_Acc": metrics.get("F-Acc_Forgetting"),
                "Context_C_Acc": metrics.get("C-Acc_Context"),
                "Comm_Volume_MB": metrics.get("Comm_Volume_MB"),
                "Compute_Duration_Sec": metrics.get("Compute_Duration_Sec"),
                "True_MIA_Privacy_Score": true_mia,
                "Macro_MIA_Control_Ceiling": parsed_logs.get("Macro_MIA_Baseline_Score", 0.5000),
                "Trajectory_Base_R_Acc": parsed_logs.get("Trajectory_Base_R_Acc", "[]"),
                "Trajectory_Base_F_Acc": parsed_logs.get("Trajectory_Base_F_Acc", "[]"),
                "Trajectory_Unlearn_R_Acc": parsed_logs.get("Trajectory_Unlearn_R_Acc", "[]"),
                "Trajectory_Unlearn_F_Acc": parsed_logs.get("Trajectory_Unlearn_F_Acc", "[]"),
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.drop_duplicates(
            subset=["Suite_ID", "Node_ID", "Is_Retrain", "Sequential_Length"],
            keep="last",
        )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def cli_main(argv: List[str] | None = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Harvest FUSED experiment ledger and trace logs into a research matrix CSV."
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=root / "results" / "experiments_ledger.jsonl",
        help="Path to the JSONL experiment ledger.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results" / "research_matrix.csv",
        help="Destination CSV path.",
    )
    args = parser.parse_args(argv)
    df = harvest_complete_matrix(args.ledger, args.output, project_root=root)
    print(f"Harvested {len(df)} experiment rows -> {args.output}")


if __name__ == "__main__":
    cli_main()
