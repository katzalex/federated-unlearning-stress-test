#!/usr/bin/env python3
"""
Hardware smoke test (~5–8 min on Apple Silicon MPS / GPU) verifying end-to-end
FUSED training, class/client unlearning, sparsity masking, and MIA scoring on
FashionMNIST before launching full CIFAR-10 suites.
"""

from __future__ import annotations

import argparse
import copy
import glob
import multiprocessing
import time
import traceback
from pathlib import Path
from typing import List, Optional, Tuple

from fused_stress.baseline_bridge import (
    ensure_baseline_on_path,
    get_baseline_dir,
    get_project_root,
)
from fused_stress.data import get_accelerated_loaders
from fused_stress.metrics import compute_granular_accuracies
from fused_stress.privacy import accelerated_mia_eval

PASS, FAIL = "[PASS]", "[FAIL]"


def clear_checkpoints() -> None:
    save_dir = get_baseline_dir() / "save_model"
    if not save_dir.exists():
        return
    removed = 0
    for ckpt in glob.glob(str(save_dir / "global_model_*.pth")):
        Path(ckpt).unlink(missing_ok=True)
        removed += 1
    if removed:
        print(f"  [ISOLATION] Cleared {removed} stale checkpoint(s) from {save_dir}")


def run_smoke_suite() -> int:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ensure_baseline_on_path()
    from algs.fused_unlearning import FUSED, apply_sparsity_mask  # type: ignore[import-not-found]
    from main import get_args, set_random_seed  # type: ignore[import-not-found]
    from utils import (  # type: ignore[import-not-found]
        baizhanting_attack,
        model_init,
        test_class_forget,
        test_client_forget,
    )

    results: List[Tuple[str, str, str]] = []

    def check(label: str, condition: bool, detail: str = "") -> bool:
        status = PASS if condition else FAIL
        results.append((status, label, detail))
        print(f"  {status}  {label}  {detail}")
        return condition

    def make_args(paradigm: str, alpha: float, num_users: int, rounds: int):
        set_random_seed(42)
        args = get_args()
        args.dataname = args.data_name = "fashionmnist"
        args.model_name = "cnn"
        args.paradigm = "fused"
        args.forget_paradigm = args.forgetparadigm = paradigm
        args.alpha = alpha
        args.num_classes = 10
        args.num_user = num_users
        args.global_epoch = rounds
        args.local_epoch = 2
        args.fraction = 1.0
        args.sparsity = 0.10
        args.cut_sample = args.cutsample = 1.0
        args.save_normal_result = args.savenormalresult = True
        args.forget_client_idx = args.forgetclientidx = [0]
        args.forget_class_idx = args.forgetclassidx = [0]
        args.device = torch.device(
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        return args

    def run_node(label: str, paradigm: str, alpha: float, rounds: int, node_tag: str) -> None:
        print(f"\n{'─' * 60}\n  NODE: {label} | paradigm={paradigm} alpha={alpha}\n{'─' * 60}")
        clear_checkpoints()
        args = make_args(paradigm, alpha, num_users=10, rounds=rounds)
        try:
            client_loaders, test_loaders, proxy_client, proxy_test = get_accelerated_loaders(args)
            base_loaders = []
            for dl in client_loaders:
                imgs, lbls = zip(*[(x, y) for x, y in dl])
                base_loaders.append(
                    DataLoader(
                        TensorDataset(torch.cat(imgs), torch.cat(lbls)),
                        batch_size=64,
                        shuffle=True,
                        drop_last=True,
                    )
                )

            case = FUSED(args)
            base_model, _ = case.train_normal(model_init(args), base_loaders, test_loaders)
            base_norm = sum(p.norm().item() for p in base_model.parameters())
            check(f"{label} — non-zero base weights", base_norm > 1.0, f"norm={base_norm:.2f}")

            if paradigm == "class":
                unlearned = case.forget_class(copy.deepcopy(base_model), base_loaders, test_loaders)
                _, _, history = test_class_forget(case, rounds - 1, unlearned, args, test_loaders)
                apply_sparsity_mask(unlearned, args.sparsity)
                mia_clients, mia_tests = base_loaders, test_loaders
            else:
                client_bk, test_bk = baizhanting_attack(
                    args, copy.deepcopy(base_loaders), copy.deepcopy(test_loaders)
                )
                unlearned = case.forget_client_train(
                    copy.deepcopy(base_model), base_loaders, test_bk
                )
                _, _, history = test_client_forget(case, rounds - 1, unlearned, args, test_loaders)
                mia_clients, mia_tests = client_bk, test_bk

            f_acc, r_acc, c_acc = compute_granular_accuracies(args, history)
            threshold = 0.95 if paradigm == "class" else 0.98
            check(f"{label} — F-Acc < {threshold}", f_acc < threshold, f"F-Acc={f_acc:.4f}")
            check(f"{label} — R-Acc > 0.60", r_acc > 0.60, f"R-Acc={r_acc:.4f}")
            check(
                f"{label} — F-Acc != R-Acc",
                abs(f_acc - r_acc) > 0.01,
                f"diff={abs(f_acc - r_acc):.4f}",
            )

            tmp_dir = get_project_root() / "outputs" / f"_smoke_{node_tag}"
            mia = accelerated_mia_eval(
                args,
                unlearned,
                case,
                copy.deepcopy(base_model),
                mia_clients,
                mia_tests,
                proxy_client,
                proxy_client,
                proxy_test,
                tmp_dir,
            )
            check(f"{label} — MIA returned real score", mia != 0.50, f"MIA={mia:.4f}")
        except Exception:
            traceback.print_exc()
            results.append((FAIL, label, "Unhandled exception"))

    t0 = time.perf_counter()
    run_node("A: class alpha=1.0", "class", 1.0, 10, "A_cls_a10")
    run_node("B: class alpha=0.5", "class", 0.5, 10, "B_cls_a05")
    run_node("C: client alpha=1.0", "client", 1.0, 10, "C_cli_a10")
    run_node("D: class alpha=0.1", "class", 0.1, 10, "D_cls_a01")
    elapsed = time.perf_counter() - t0

    failed = sum(1 for status, _, _ in results if status == FAIL)
    passed = sum(1 for status, _, _ in results if status == PASS)
    print(f"\nSmoke test finished in {elapsed / 60:.1f} min | PASS={passed} FAIL={failed}")
    return 0 if failed == 0 else 1


def cli_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="FashionMNIST hardware smoke suite verifying FUSED training, unlearning, and MIA scoring."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the 4 FashionMNIST smoke nodes and exit without launching PyTorch.",
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        nodes = [
            ("A_cls_a10", "class", 1.0, 10),
            ("B_cls_a05", "class", 0.5, 10),
            ("C_cli_a10", "client", 1.0, 10),
            ("D_cls_a01", "class", 0.1, 10),
        ]
        print("[DRY-RUN] FashionMNIST smoke suite nodes:")
        for tag, mode, alpha, num_clients in nodes:
            print(f"  - {tag}: mode={mode}, alpha={alpha}, num_clients={num_clients}")
        return 0
    multiprocessing.set_start_method("fork", force=True)
    return run_smoke_suite()


if __name__ == "__main__":
    raise SystemExit(cli_main())
