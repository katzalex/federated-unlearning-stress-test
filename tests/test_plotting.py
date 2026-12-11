import json

import pandas as pd

from fused_stress.baseline_bridge import get_project_root
from fused_stress.plotting import generate_all_figures, generate_run_plots


def test_generate_all_figures_from_canonical_matrix(tmp_path):
    matrix_csv = get_project_root() / "results" / "research_matrix.csv"
    assert matrix_csv.exists()

    df = pd.read_csv(matrix_csv)
    assert len(df) == 27

    paths = generate_all_figures(matrix_csv, tmp_path, transparent=True)
    assert len(paths) == 5
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000
        transparent = p.with_name(f"{p.stem}_transparent.png")
        assert transparent.exists() and transparent.stat().st_size > 10_000


def test_generate_run_plots(tmp_path):
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    (metrics_dir / "utility_metrics.json").write_text(
        json.dumps(
            {
                "if_retrain": False,
                "forget_mode": "class",
                "alpha": 0.5,
                "summary_metrics": {
                    "R-Acc_Retaining": 0.574,
                    "F-Acc_Forgetting": 0.094,
                    "C-Acc_Context": 0.740,
                    "MIA_Mean_Privacy": 0.815,
                },
            }
        ),
        encoding="utf-8",
    )

    saved = generate_run_plots(tmp_path)
    assert len(saved) == 2
    assert all(p.exists() and p.stat().st_size > 5_000 for p in saved)
