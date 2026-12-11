"""
data.py — Federated non-IID DataLoader utilities, safe tensor cloning,
retraining partition builders, and client-participation sampling.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .baseline_bridge import ensure_baseline_on_path


def apply_participation_mask(
    client_loaders: Sequence[Any],
    num_users: int,
    fraction: float,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    """
    Sample active client indices for a federated round without replacement.
    Does not mutate ``client_loaders`` so client index alignment is preserved.
    """
    k = max(1, int(num_users * fraction))
    if rng is not None:
        return rng.choice(num_users, size=k, replace=False).tolist()
    return np.random.choice(num_users, size=k, replace=False).tolist()


def _extract_tensors(loader: Any) -> Tuple[Any, Any]:
    import torch

    ds = loader.dataset
    if hasattr(ds, "tensors"):
        return ds.tensors[0].clone().detach(), ds.tensors[1].clone().detach()
    if hasattr(ds, "images") and hasattr(ds, "labels"):
        return ds.images.clone().detach(), ds.labels.clone().detach()
    all_imgs, all_lbls = [], []
    for batch_x, batch_y in loader:
        all_imgs.append(batch_x.cpu())
        all_lbls.append(batch_y.cpu())
    return torch.cat(all_imgs), torch.cat(all_lbls)


def clone_loader(loader: Any, batch_size: int) -> Any:
    """Materialize a standalone DataLoader safe for repeated training & BatchNorm."""
    from torch.utils.data import DataLoader, TensorDataset

    imgs, lbls = _extract_tensors(loader)
    total_samples = len(imgs)
    local_bs = min(total_samples, batch_size)

    if local_bs < 2:
        imgs = imgs.repeat(2, *([1] * (imgs.ndim - 1)))[:2]
        lbls = lbls.repeat(2)[:2]
        local_bs = 2
        total_samples = 2

    should_drop = total_samples >= batch_size
    return DataLoader(
        TensorDataset(imgs, lbls),
        batch_size=local_bs,
        shuffle=True,
        drop_last=should_drop,
    )


def make_retrain_loader(
    loader: Any,
    paradigm: str,
    user_idx: int,
    forget_client_idx: Sequence[int],
    forget_class_idx: Sequence[int],
    batch_size: int,
) -> Any:
    """Build an exact-retraining client DataLoader with forgotten data excluded."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    imgs, lbls = _extract_tensors(loader)
    sample_shape = imgs.shape[1:] if len(imgs) > 0 else (3, 32, 32)

    if paradigm == "client" and user_idx in forget_client_idx:
        imgs = torch.empty((0, *sample_shape), dtype=imgs.dtype)
        lbls = torch.empty(0, dtype=torch.long)
    elif paradigm == "class":
        mask = ~torch.isin(lbls, torch.tensor(list(forget_class_idx), dtype=lbls.dtype))
        imgs, lbls = imgs[mask], lbls[mask]

    total_samples = len(imgs)
    local_bs = min(total_samples, batch_size)

    if local_bs < 2:
        imgs = torch.zeros((2, *sample_shape), dtype=imgs.dtype)
        lbls = torch.zeros(2, dtype=torch.long)
        local_bs = 2
        total_samples = 2

    should_drop = total_samples >= batch_size
    return DataLoader(
        TensorDataset(imgs, lbls),
        batch_size=local_bs,
        shuffle=True,
        drop_last=should_drop,
    )


def build_relabelled_class_loaders(
    client_loaders: Sequence[Any],
    forget_class_idx: Sequence[int],
    num_classes: int = 10,
    batch_size: int = 128,
) -> List[Any]:
    """
    Create FUSED class-overwriting loaders where samples belonging to
    ``forget_class_idx`` are randomly reassigned to an alternative class.
    """
    import torch
    from torch.utils.data import DataLoader

    forget_set = set(forget_class_idx)
    processed: List[Any] = []
    for loader in client_loaders:
        train_ls = []
        for data, target in loader:
            for d, t in zip(data, target):
                lbl = int(t.item())
                if lbl in forget_set:
                    candidates = [c for c in range(num_classes) if c != lbl]
                    lbl = int(np.random.choice(candidates))
                train_ls.append((d, torch.tensor(lbl)))
        processed.append(DataLoader(train_ls, batch_size=batch_size, shuffle=True))
    return processed


def get_accelerated_loaders(args: Any) -> Tuple[List[Any], List[Any], List[Any], List[Any]]:
    """
    Initialize upstream Dirichlet-partitioned federated datasets with
    ``num_workers=0`` (MPS/macOS-safe) and materialize them into in-memory
    ``LabelledTensorDataset`` wrappers preserving ``.targets`` and ``.data``.
    """
    import torch
    from torch.utils.data import DataLoader, Dataset

    class LabelledTensorDataset(Dataset):
        def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
            assert len(images) == len(labels)
            self.images = images
            self.labels = labels
            self.targets = labels
            self.data = images

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            return self.images[idx], self.labels[idx]

    ensure_baseline_on_path()
    from dataset.generate_data import data_init as data_init_raw  # type: ignore[import-not-found]

    original_init = DataLoader.__init__

    def patched_init(self: Any, dataset: Any, **kwargs: Any) -> None:
        kwargs["num_workers"] = 0
        kwargs.pop("persistent_workers", None)
        original_init(self, dataset, **kwargs)

    DataLoader.__init__ = patched_init  # type: ignore[method-assign]
    try:
        client_raw, test_loaders, proxy_client_raw, proxy_test = data_init_raw(args)
    finally:
        DataLoader.__init__ = original_init  # type: ignore[method-assign]

    def to_labelled(loader: Any) -> LabelledTensorDataset:
        all_imgs, all_lbls = [], []
        for imgs, lbls in loader:
            all_imgs.append(imgs)
            all_lbls.append(lbls)
        if not all_imgs:
            return LabelledTensorDataset(
                torch.zeros(2, 1, 28, 28),
                torch.zeros(2, dtype=torch.long),
            )
        return LabelledTensorDataset(torch.cat(all_imgs), torch.cat(all_lbls))

    bs = getattr(args, "local_batch_size", 64)
    def wrap(raw: Any) -> Any:
        return [
            DataLoader(to_labelled(ld), batch_size=bs, shuffle=False, num_workers=0)
            for ld in raw
        ]
    return wrap(client_raw), test_loaders, wrap(proxy_client_raw), proxy_test
