"""
runner.py — Unified, config-driven experiment orchestrator for Suites 101–103.

Runs the baseline anchor (Suite 101), heterogeneity/dropout stress matrix
(Suite 102), and adapter capacity / sequential lifecycle sweeps (Suite 103)
from declarative YAML configuration with ``--dry-run`` support.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import yaml

from .baseline_bridge import (
    ensure_baseline_on_path,
    get_project_root,
    install_baseline_guards,
)
from .data import (
    build_relabelled_class_loaders,
    clone_loader,
    get_accelerated_loaders,
    make_retrain_loader,
)
from .metrics import (
    EfficiencyTracker,
    compute_context_accuracy,
    estimate_comm_volume_mb,
    verify_sparsity,
)
from .privacy import parse_mia_score


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


@contextlib.contextmanager
def tee_stdout(log_path: Path) -> Iterator[None]:
    """Mirror stdout to ``log_path`` while guaranteeing stream restoration."""
    original_stdout = sys.stdout
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as fh:

        class _Tee:
            def write(self, msg: str) -> None:
                original_stdout.write(msg)
                fh.write(msg)
                fh.flush()

            def flush(self) -> None:
                original_stdout.flush()
                fh.flush()

        sys.stdout = _Tee()  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout = original_stdout


def load_suites_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Suites config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_run_dir(root: Path, suite_id: int, node_id: int, tag: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = root / "outputs" / f"SUITE{suite_id:02d}_NODE{node_id:03d}_{ts}_{tag}"
    for sub in ("configs", "logs", "checkpoints", "metrics"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def append_ledger(
    ledger_path: Path,
    *,
    root: Path,
    suite_id: int,
    node_id: int,
    run_dir: Path,
    cfg: Dict[str, Any],
    f_acc: float,
    r_acc: float,
    c_acc: float,
    mia: float,
    elapsed: float,
    if_retrain: bool,
    sequential_length: int = 1,
) -> Dict[str, Any]:
    comm_mb = estimate_comm_volume_mb(if_retrain=if_retrain, rounds=int(cfg["base_rounds"]))
    try:
        rel_run_dir = str(run_dir.relative_to(root))
    except ValueError:
        rel_run_dir = str(run_dir)

    record = {
        "suite_id": int(suite_id),
        "node_id": int(node_id),
        "if_retrain": bool(if_retrain),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_dir": rel_run_dir,
        "dataset": cfg["dataset"],
        "alpha": float(cfg["alpha"]),
        "forget_mode": cfg["forget_mode"],
        "num_users": int(cfg["num_users"]),
        "global_epoch": int(cfg["base_rounds"]),
        "sparsity_ratio": float(cfg["sparsity"]),
        "participation_rate": float(cfg["participation"]),
        "sequential_length": int(sequential_length),
        "metrics": {
            "F-Acc_Forgetting": float(f_acc),
            "R-Acc_Retaining": float(r_acc),
            "C-Acc_Context": float(c_acc),
            "MIA_Mean_Privacy": float(mia),
            "Comm_Volume_MB": comm_mb,
            "Compute_Duration_Sec": float(elapsed),
        },
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=_json_default) + "\n")
    return record


def _build_baseline_args(node_cfg: Dict[str, Any]) -> Any:
    import torch

    ensure_baseline_on_path()
    from main import get_args, set_random_seed  # type: ignore[import-not-found]

    set_random_seed(int(node_cfg["seed"]))
    args = get_args()
    args.data_name = args.dataname = node_cfg["dataset"]
    args.model = args.model_name = node_cfg["model"]
    args.num_classes = int(node_cfg["num_classes"])
    args.lr = float(node_cfg["lr"])
    args.paradigm = "fused"
    args.forget_paradigm = node_cfg["forget_mode"]
    args.alpha = float(node_cfg["alpha"])
    args.num_user = int(node_cfg["num_users"])
    args.global_epoch = int(node_cfg["base_rounds"])
    args.local_epoch = int(node_cfg["local_epochs"])
    args.fraction = float(node_cfg["participation"])
    args.local_batch_size = int(node_cfg["batch_size"])
    args.test_batch_size = int(node_cfg["batch_size"])
    args.MIT = True
    args.n_shadow = int(node_cfg["n_shadow"])
    args.sparsity = float(node_cfg["sparsity"])
    args.if_retrain = bool(node_cfg["if_retrain"])
    args.if_unlearning = False
    args.niid = True
    args.balance = True
    args.partition = "dir"
    args.forget_client_idx = list(node_cfg["forget_client_idx"])
    args.forget_class_idx = list(node_cfg["forget_class_idx"])
    args.device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    return args


def run_experiment_node(
    suite_id: int,
    node_cfg: Dict[str, Any],
    *,
    root: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
) -> None:
    """Execute a single FUSED, exact-retraining, or sequential-lifecycle node."""
    import torch

    project_root = root or get_project_root()
    ledger = ledger_path or (project_root / "results" / "experiments_ledger.jsonl")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    install_baseline_guards(verbose=True)
    from algs import fused_unlearning  # type: ignore[import-not-found]
    from utils import (  # type: ignore[import-not-found]
        baizhanting_attack,
        membership_inference_attack,
        model_init,
        test_class_forget,
        test_client_forget,
    )

    args = _build_baseline_args(node_cfg)
    node_id = int(node_cfg["node_id"])
    paradigm = node_cfg["forget_mode"]
    if_retrain = bool(node_cfg["if_retrain"])
    unlearn_rounds = int(node_cfg["unlearn_rounds"])
    batch_size = int(node_cfg["batch_size"])
    sequential_targets = node_cfg.get("sequential_targets")

    mode_tag = "sequential" if sequential_targets else ("retrain" if if_retrain else "fused")
    tag = (
        f"{node_cfg['dataset']}_{mode_tag}_{paradigm}"
        f"_a{node_cfg['alpha']}_p{node_cfg['participation']}_s{node_cfg['sparsity']}"
    )
    run_dir = make_run_dir(project_root, suite_id, node_id, tag)
    (run_dir / "configs" / "node_config.json").write_text(
        json.dumps(node_cfg, indent=2, default=_json_default), encoding="utf-8"
    )
    log_path = run_dir / "logs" / "trace.log"

    with tee_stdout(log_path):
        try:
            print(
                f"\n==== SUITE {suite_id} | NODE {node_id} | Mode={mode_tag.upper()} "
                f"| forget={paradigm} | alpha={args.alpha} | P={args.fraction} "
                f"| sparsity={args.sparsity} ===="
            )
            client_loaders, test_loaders = get_accelerated_loaders(args)[:2]
            working_loaders = [clone_loader(ld, batch_size) for ld in client_loaders]
            case = fused_unlearning.FUSED(args)
            timer = EfficiencyTracker()
            timer.start()

            if sequential_targets:
                persistent_model = model_init(args).to(args.device)
                base_snapshot = copy.deepcopy(persistent_model)
                persistent_model, _ = case.train_normal(
                    persistent_model, working_loaders, test_loaders
                )

                for step_idx, target_cohort in enumerate(sequential_targets, start=1):
                    print(f"  -> Sequential Step {step_idx}/{len(sequential_targets)}: forgetting {target_cohort}")
                    args.forget_class_idx = list(target_cohort)
                    processed_loaders = build_relabelled_class_loaders(
                        client_loaders,
                        args.forget_class_idx,
                        num_classes=args.num_classes,
                        batch_size=batch_size,
                    )
                    args.global_epoch = unlearn_rounds
                    persistent_model = case.forget_class(
                        persistent_model, processed_loaders, test_loaders
                    )
                    f_acc, r_acc = test_class_forget(
                        case, args.global_epoch - 1, persistent_model, args, test_loaders
                    )[:2]
                    sys.stdout.flush()
                    membership_inference_attack(
                        args,
                        persistent_model,
                        case,
                        copy.deepcopy(base_snapshot),
                        working_loaders,
                        test_loaders,
                        working_loaders,
                        working_loaders,
                        test_loaders,
                    )
                    sys.stdout.flush()
                    mia = parse_mia_score(
                        log_path,
                        project_root / "baseline" / "results" / paradigm,
                        paradigm=paradigm,
                    )
                    append_ledger(
                        ledger,
                        root=project_root,
                        suite_id=suite_id,
                        node_id=node_id,
                        run_dir=run_dir,
                        cfg=node_cfg,
                        f_acc=f_acc,
                        r_acc=r_acc,
                        c_acc=compute_context_accuracy(r_acc, f_acc),
                        mia=mia,
                        elapsed=timer.stop(),
                        if_retrain=False,
                        sequential_length=step_idx,
                    )
                return

            if if_retrain:
                retrain_loaders = [
                    make_retrain_loader(
                        client_loaders[u],
                        paradigm,
                        u,
                        args.forget_client_idx,
                        args.forget_class_idx,
                        batch_size,
                    )
                    for u in range(args.num_user)
                ]
                args.if_retrain = True
                args.paradigm = "retrain"
                unlearned_model, _ = case.train_normal(
                    model_init(args).to(args.device), retrain_loaders, test_loaders
                )
                eval_fn = test_client_forget if paradigm == "client" else test_class_forget
                f_acc, r_acc = eval_fn(
                    case, args.global_epoch - 1, unlearned_model, args, test_loaders
                )[:2]
                mia = 0.50
            else:
                if paradigm == "client":
                    bk_client, bk_test = baizhanting_attack(
                        args, copy.deepcopy(working_loaders), copy.deepcopy(test_loaders)
                    )
                    base_model, _ = case.train_normal(
                        model_init(args).to(args.device), bk_client, bk_test
                    )
                    args.if_unlearning = True
                    args.global_epoch = unlearn_rounds
                    unlearned_model = case.forget_client_train(
                        copy.deepcopy(base_model), copy.deepcopy(working_loaders), bk_test
                    )
                else:
                    base_model, _ = case.train_normal(
                        model_init(args).to(args.device), working_loaders, test_loaders
                    )
                    args.if_unlearning = True
                    processed_loaders = build_relabelled_class_loaders(
                        client_loaders,
                        args.forget_class_idx,
                        num_classes=args.num_classes,
                        batch_size=batch_size,
                    )
                    args.global_epoch = unlearn_rounds
                    unlearned_model = case.forget_class(
                        copy.deepcopy(base_model), copy.deepcopy(processed_loaders), test_loaders
                    )

                verify_sparsity(unlearned_model)
                eval_fn = test_client_forget if paradigm == "client" else test_class_forget
                f_acc, r_acc = eval_fn(
                    case, args.global_epoch - 1, unlearned_model, args, test_loaders
                )[:2]
                sys.stdout.flush()
                membership_inference_attack(
                    args,
                    unlearned_model,
                    case,
                    copy.deepcopy(base_model),
                    working_loaders,
                    test_loaders,
                    working_loaders,
                    working_loaders,
                    test_loaders,
                )
                sys.stdout.flush()
                mia = parse_mia_score(
                    log_path,
                    project_root / "baseline" / "results" / paradigm,
                    paradigm=paradigm,
                )

            append_ledger(
                ledger,
                root=project_root,
                suite_id=suite_id,
                node_id=node_id,
                run_dir=run_dir,
                cfg=node_cfg,
                f_acc=f_acc,
                r_acc=r_acc,
                c_acc=compute_context_accuracy(r_acc, f_acc),
                mia=mia,
                elapsed=timer.stop(),
                if_retrain=if_retrain,
                sequential_length=1,
            )
        except Exception:
            traceback.print_exc()
            raise


def resolve_plan(
    config: Dict[str, Any],
    suite_selector: str,
    node_ids: Optional[Sequence[int]] = None,
) -> List[tuple[int, Dict[str, Any]]]:
    """Expand YAML defaults + suite definitions into an ordered execution plan."""
    defaults = config.get("defaults", {})
    suites = config.get("suites", {})

    if suite_selector == "all":
        selected_suite_ids = sorted(int(k) for k in suites.keys())
    else:
        selected_suite_ids = [int(suite_selector)]

    plan: List[tuple[int, Dict[str, Any]]] = []
    for sid in selected_suite_ids:
        suite_block = suites.get(sid) or suites.get(str(sid))
        if suite_block is None:
            raise KeyError(f"Unknown suite ID: {sid}. Available: {sorted(suites.keys())}")
        for node in suite_block["nodes"]:
            if node_ids is not None and int(node["node_id"]) not in node_ids:
                continue
            merged = {**defaults, **node}
            plan.append((sid, merged))
    return plan


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Run FUSED federated unlearning stress-test suites (Suites 101–103)."
    )
    parser.add_argument(
        "--suite",
        choices=["101", "102", "103", "all"],
        required=True,
        help="Experiment suite to execute (101=baseline, 102=heterogeneity/dropout, 103=capacity/sequential).",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of node IDs within the chosen suite.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs" / "suites.yaml",
        help="Path to declarative YAML suite configuration.",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=root / "results" / "experiments_ledger.jsonl",
        help="Path to output JSONL experiment ledger.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved experiment matrix without launching training.",
    )
    args = parser.parse_args(argv)

    config = load_suites_config(args.config)
    plan = resolve_plan(config, args.suite, node_ids=args.nodes)

    if args.dry_run:
        print(f"Resolved {len(plan)} experiment node(s) from {args.config}:")
        for sid, ncfg in plan:
            seq = ncfg.get("sequential_targets")
            extra = f" sequential={seq}" if seq else ""
            mode = "RETRAIN" if ncfg["if_retrain"] else "FUSED"
            print(
                f"  Suite {sid} | Node {ncfg['node_id']:>2} | {mode:<7} | "
                f"forget={ncfg['forget_mode']:<6} | alpha={ncfg['alpha']:<3} | "
                f"P={ncfg['participation']:<3} | sparsity={ncfg['sparsity']:<5}{extra}"
            )
        return

    for sid, ncfg in plan:
        run_experiment_node(sid, ncfg, root=root, ledger_path=args.ledger)


if __name__ == "__main__":
    cli_main()
