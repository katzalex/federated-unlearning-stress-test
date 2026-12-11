import numpy as np

from fused_stress.baseline_bridge import get_project_root
from fused_stress.data import apply_participation_mask
from fused_stress.runner import cli_main, load_suites_config, resolve_plan


def test_suites_yaml_covers_all_25_nodes():
    cfg = load_suites_config(get_project_root() / "configs" / "suites.yaml")
    plan = resolve_plan(cfg, "all")
    # Suite 101 (4) + Suite 102 (16) + Suite 103 (5, with node 5 expanding 3 sequential steps)
    assert len(plan) == 25

    s101 = resolve_plan(cfg, "101")
    s102 = resolve_plan(cfg, "102")
    s103 = resolve_plan(cfg, "103")
    assert len(s101) == 4
    assert len(s102) == 16
    assert len(s103) == 5

    # Verify node filtering
    subset = resolve_plan(cfg, "102", node_ids=[9, 13])
    assert [n["node_id"] for _, n in subset] == [9, 13]


def test_runner_cli_dry_run(capsys):
    cli_main(["--suite", "101", "--dry-run"])
    out = capsys.readouterr().out
    assert "Resolved 4 experiment node(s)" in out
    assert "Suite 101" in out


def test_apply_participation_mask_reproducible():
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    idx1 = apply_participation_mask(list(range(50)), num_users=50, fraction=0.5, rng=rng1)
    idx2 = apply_participation_mask(list(range(50)), num_users=50, fraction=0.5, rng=rng2)
    assert idx1 == idx2
    assert len(idx1) == 25
    assert len(set(idx1)) == 25
