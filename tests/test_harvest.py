import json

import pytest

from fused_stress.harvest import dissect_multiline_trace_log, harvest_complete_matrix
from fused_stress.privacy import parse_mia_score


def test_dissect_multiline_trace_log_extracts_trajectories_and_mia(tmp_path):
    log = tmp_path / "trace.log"
    log.write_text(
        "\n".join(
            [
                "Epoch=0, avg_f_acc=0.65, avg_r_acc=0.40",
                "Epoch=1, avg_f_acc=0.70, avg_r_acc=0.55",
                "Epoch=0, Remember Test Acc=0.60, Forget Test Acc=0.25",
                "Epoch=1, Remember Test Acc=0.62, Forget Test Acc=0.10",
                "Accuracy score for class 0:",
                "0.8210",
                "Accuracy score for class 1:",
                "0.9500",
                "Accuracy score for class 2:",
                "0.9700",
            ]
        ),
        encoding="utf-8",
    )

    parsed = dissect_multiline_trace_log(log)
    assert parsed["True_Target_MIA_Score"] == pytest.approx(0.8210)
    assert parsed["Macro_MIA_Baseline_Score"] == pytest.approx(0.9600)
    assert json.loads(parsed["Trajectory_Base_R_Acc"]) == [0.40, 0.55]
    assert json.loads(parsed["Trajectory_Unlearn_F_Acc"]) == [0.25, 0.10]

    # parse_mia_score also parses the same trace cleanly
    assert parse_mia_score(log, paradigm="class") == pytest.approx((0.821 + 0.95 + 0.97) / 3)


def test_harvest_complete_matrix_preserves_sequential_steps(tmp_path):
    run_dir = tmp_path / "outputs" / "SUITE103_NODE005"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "logs" / "trace.log").write_text(
        "Accuracy score for class 0:\n0.7136\nAccuracy score for class 1:\n0.7200\n",
        encoding="utf-8",
    )

    ledger = tmp_path / "ledger.jsonl"
    rows = []
    for step, f_acc in [(1, 0.083), (2, 0.153), (3, 0.014)]:
        rows.append(
            json.dumps(
                {
                    "suite_id": 103,
                    "node_id": 5,
                    "if_retrain": False,
                    "run_dir": "outputs/SUITE103_NODE005",
                    "alpha": 1.0,
                    "forget_mode": "class",
                    "num_users": 50,
                    "sparsity_ratio": 0.10,
                    "participation_rate": 1.0,
                    "sequential_length": step,
                    "metrics": {
                        "R-Acc_Retaining": 0.58,
                        "F-Acc_Forgetting": f_acc,
                        "C-Acc_Context": 0.5 * (0.58 + (1.0 - f_acc)),
                        "Comm_Volume_MB": 24.23,
                        "Compute_Duration_Sec": 100.0,
                    },
                }
            )
        )
    ledger.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_csv = tmp_path / "matrix.csv"
    df = harvest_complete_matrix(ledger, out_csv, project_root=tmp_path)
    assert out_csv.exists()
    assert len(df) == 3
    assert sorted(df["Sequential_Length"].tolist()) == [1, 2, 3]
    assert df["True_MIA_Privacy_Score"].iloc[0] == pytest.approx(0.7136)
