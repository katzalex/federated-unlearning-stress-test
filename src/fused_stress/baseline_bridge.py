"""
baseline_bridge.py — Controlled bridge to the upstream FUSED (CVPR 2025) baseline.

Keeps upstream source code in ``baseline/`` unmodified while applying two
in-memory runtime guards required for realistic non-IID stress testing:
  1. ``protected_init_network``: prevents global Xavier re-initialization from
     wiping pre-trained ResNet18 backbone weights, re-initializing only the
     classification head (``fc``).
  2. ``protected_erase_forget_class``: prevents PyTorch DataLoader crashes when
     severe Dirichlet skew (alpha=0.1) leaves a client with <2 retained samples
     after filtering out the forgotten class inside the shadow-model MIA loop.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, List, Optional


def get_project_root() -> Path:
    """Resolve the repository root regardless of current working directory."""
    return Path(__file__).resolve().parents[2]


def get_baseline_dir() -> Path:
    return get_project_root() / "baseline"


def ensure_baseline_on_path() -> Path:
    """Ensure ``baseline/`` is importable without polluting global site-packages."""
    baseline_dir = get_baseline_dir()
    baseline_str = str(baseline_dir)
    if baseline_str not in sys.path:
        sys.path.insert(0, baseline_str)
    return baseline_dir


def install_baseline_guards(verbose: bool = True) -> Any:
    """
    Import upstream ``baseline/utils.py`` and attach non-destructive runtime
    guards for pre-trained backbone preservation and low-sample non-IID safety.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    ensure_baseline_on_path()
    import utils as baseline_utils  # type: ignore[import-not-found]

    def protected_init_network(
        model: Any,
        method: str = "xavier",
        exclude: str = "embedding",
        seed: int = 123,
    ) -> None:
        if verbose:
            print(
                "[GUARD] Intercepted baseline init_network: preserving pre-trained "
                "backbone weights; re-initializing classification head (fc) only."
            )
        target_fc = None
        if hasattr(model, "model") and hasattr(model.model, "fc"):
            target_fc = model.model.fc
        elif hasattr(model, "fc"):
            target_fc = model.fc

        if target_fc is not None:
            torch.nn.init.kaiming_normal_(target_fc.weight)
            if target_fc.bias is not None:
                torch.nn.init.constant_(target_fc.bias, 0)

    def protected_erase_forget_class(
        args: Any,
        client_all_loaders: List[Optional[DataLoader]],
    ) -> List[Optional[DataLoader]]:
        safe_loaders: List[Optional[DataLoader]] = []
        for ld in client_all_loaders:
            if ld is None:
                safe_loaders.append(None)
                continue
            try:
                ds = ld.dataset
                if hasattr(ds, "tensors"):
                    imgs, lbls = ds.tensors[0], ds.tensors[1]
                elif hasattr(ds, "images") and hasattr(ds, "labels"):
                    imgs, lbls = ds.images, ds.labels
                else:
                    all_imgs, all_lbls = [], []
                    for batch_x, batch_y in ld:
                        all_imgs.append(batch_x)
                        all_lbls.append(batch_y)
                    imgs, lbls = torch.cat(all_imgs), torch.cat(all_lbls)

                forget_tensor = torch.tensor(args.forget_class_idx, device=lbls.device)
                mask = ~torch.isin(lbls, forget_tensor)
                f_imgs, f_lbls = imgs[mask], lbls[mask]

                if len(f_imgs) < 2:
                    sample_shape = imgs.shape[1:] if len(imgs) > 0 else (3, 32, 32)
                    f_imgs = torch.zeros((2, *sample_shape), dtype=imgs.dtype)
                    f_lbls = torch.zeros(2, dtype=torch.long)

                local_bs = min(len(f_imgs), args.local_batch_size)
                should_drop = len(f_imgs) >= args.local_batch_size
                safe_loaders.append(
                    DataLoader(
                        TensorDataset(f_imgs, f_lbls),
                        batch_size=local_bs,
                        shuffle=True,
                        drop_last=should_drop,
                    )
                )
            except Exception:
                safe_loaders.append(ld)
        return safe_loaders

    baseline_utils.init_network = protected_init_network
    baseline_utils.erase_forget_class = protected_erase_forget_class
    return baseline_utils
