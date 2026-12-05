import glob
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ShardInfo:
    path: str
    n: int


def _list_shards(cache_root: str, split: str, target_len: int) -> list[str]:
    pat = os.path.join(cache_root, split, f"autsl_{split}_T{int(target_len)}_shard*.npz")
    shards = sorted(glob.glob(pat))
    if not shards:
        raise FileNotFoundError(f"No shards found for split={split} under: {pat}")
    return shards


class AUTSLHolisticCacheDataset(Dataset):
    """The cached AUTSL landmarks, read from sharded ``.npz`` files.

    Two access modes:

    ``preload=False`` (default)
        One shard is held in memory at a time. Fine for sequential reads, but
        pathological under ``shuffle=True``: consecutive indices land in
        different shards and each access re-reads a ~25 MB file. Measured at
        about 30 samples/s, i.e. a quarter of an hour per training epoch.

    ``preload=True``
        Every shard is concatenated into memory once (about 1.4 GB for the
        training split). Access is then an array slice. Use this for training
        and pair it with ``num_workers=0``, since each worker process would
        otherwise copy the whole array.
    """

    def __init__(
        self,
        cache_root: str,
        split: str,
        target_len: int = 50,
        include_mask: bool = True,
        preload: bool = False,
    ):
        super().__init__()
        self.cache_root = cache_root
        self.split = split
        self.target_len = int(target_len)
        self.include_mask = bool(include_mask)
        self.preload = bool(preload)

        shard_paths = _list_shards(cache_root, split, target_len=self.target_len)

        self.shards: list[ShardInfo] = []
        self._prefix: list[int] = [0]
        for p in shard_paths:
            with np.load(p, allow_pickle=True) as d:
                n = int(d["y"].shape[0])
            self.shards.append(ShardInfo(path=p, n=n))
            self._prefix.append(self._prefix[-1] + n)

        self._loaded_shard_idx: int | None = None
        self._loaded: dict[str, np.ndarray] | None = None

        self._all: dict[str, np.ndarray] | None = None
        if self.preload:
            self._preload_all(shard_paths)

    def _preload_all(self, shard_paths: list[str]) -> None:
        """Concatenate every shard into one set of arrays."""
        xs, ms, ys = [], [], []
        for p in shard_paths:
            with np.load(p, allow_pickle=True) as d:
                xs.append(d["X"].astype(np.float32))
                ms.append(d["M"].astype(np.uint8))
                ys.append(d["y"].astype(np.int64))
        self._all = {
            "X": np.concatenate(xs, axis=0),
            "M": np.concatenate(ms, axis=0),
            "y": np.concatenate(ys, axis=0),
        }
        del xs, ms, ys

    def __len__(self) -> int:
        return int(self._prefix[-1])

    def _find_shard(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        lo = 0
        hi = len(self._prefix) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._prefix[mid + 1] <= idx:
                lo = mid + 1
            else:
                hi = mid
        shard_idx = lo
        local_idx = idx - self._prefix[shard_idx]
        return shard_idx, local_idx

    def _load_shard(self, shard_idx: int):
        if self._loaded_shard_idx == shard_idx and self._loaded is not None:
            return
        p = self.shards[shard_idx].path
        d = np.load(p, allow_pickle=True)
        # Keep only what we need in memory
        self._loaded = {
            "X": d["X"].astype(np.float32),
            "M": d["M"].astype(np.uint8),
            "y": d["y"].astype(np.int64),
        }
        self._loaded_shard_idx = shard_idx

    def get_num_classes(self) -> int:
        # AUTSL is 226 classes (0..225) but compute from data for safety
        max_y = -1
        for s in self.shards:
            with np.load(s.path, allow_pickle=True) as d:
                y = d["y"]
                if y.size:
                    max_y = max(max_y, int(np.max(y)))
        return int(max_y + 1)

    def iter_all_labels(self):
        for s in self.shards:
            with np.load(s.path, allow_pickle=True) as d:
                y = d["y"].astype(np.int64)
            for v in y.tolist():
                yield int(v)

    def sample(self, idx: int) -> tuple[np.ndarray, np.ndarray, int]:
        """Raw ``(X, M, y)`` for one index, from memory or from its shard."""
        if self._all is not None:
            i = int(idx)
            return self._all["X"][i], self._all["M"][i], int(self._all["y"][i])

        shard_idx, local_idx = self._find_shard(int(idx))
        self._load_shard(shard_idx)
        assert self._loaded is not None
        return (
            self._loaded["X"][local_idx],
            self._loaded["M"][local_idx],
            int(self._loaded["y"][local_idx]),
        )

    def __getitem__(self, idx: int):
        X, M, y = self.sample(idx)

        T = int(X.shape[0])
        x_flat = X.reshape(T, -1)  # (T,225)
        if self.include_mask:
            m_flat = M.astype(np.float32)  # (T,75)
            x = np.concatenate([x_flat, m_flat], axis=1).astype(np.float32)  # (T,300)
        else:
            x = x_flat.astype(np.float32)

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
