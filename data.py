"""CIFAR-10 subset for the Shampoo edge-of-stability experiment.

Reads the official binary release (cifar-10-batches-bin: one label byte and 3x32x32 uint8 pixels
per record, no pickle). Pixels are scaled to [0, 1] and resized to 8x8 by exact 4x4 average pooling
(area resampling, no interpolation library). Each channel is then standardized with the mean and std
of the selected training subset; those constants are computed once and applied to both splits.

Training set: `n_per_class` examples of each class in `classes`, drawn without replacement by
numpy.random.default_rng(selection_seed) from the 50,000-image training split (batches 1-5 in order).
Held-out set: every test-split image of those classes (4,000 for four classes), in file order.
Features are flattened channel-major (C, H, W) to 3 * 8 * 8 = 192; targets are one-hot rows e_y.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

RECORD = 1 + 3 * 32 * 32


class Split(NamedTuple):
    x: np.ndarray       # (n, 192) float64
    y: np.ndarray       # (n,) int class position in `classes`
    onehot: np.ndarray  # (n, len(classes)) float64
    index: np.ndarray   # (n,) index into the original CIFAR-10 split


def _read(paths):
    raw = np.concatenate([np.fromfile(p, dtype=np.uint8) for p in paths])
    if raw.size % RECORD:
        raise ValueError(f"CIFAR binary files {paths} are not a whole number of records")
    rec = raw.reshape(-1, RECORD)
    return rec[:, 0].astype(np.int64), rec[:, 1:].reshape(-1, 3, 32, 32)


def _sha256(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Cifar4:
    data_dir: str = "/n/netscratch/kempner_sham_lab/Everyone/erolstad/data/cifar10/cifar-10-batches-bin"
    classes: tuple[int, ...] = (0, 1, 2, 3)
    n_per_class: int = 250
    selection_seed: int = 0
    resize: int = 8

    def load(self):
        """Return (train Split, test Split, info) where info records indices, constants and hashes."""
        root = Path(self.data_dir)
        train_files = [root / f"data_batch_{i}.bin" for i in range(1, 6)]
        test_files = [root / "test_batch.bin"]
        if 32 % self.resize:
            raise ValueError("resize must divide 32")
        y_all, img_all = _read(train_files)
        y_test_all, img_test_all = _read(test_files)

        rng = np.random.default_rng(self.selection_seed)
        train_idx = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(y_all == c), self.n_per_class, replace=False) for c in self.classes]))
        test_idx = np.flatnonzero(np.isin(y_test_all, self.classes))

        def pool(img):
            k = 32 // self.resize
            x = img.astype(np.float64) / 255.0
            return x.reshape(len(x), 3, self.resize, k, self.resize, k).mean(axis=(3, 5))

        x_train, x_test = pool(img_all[train_idx]), pool(img_test_all[test_idx])
        mean = x_train.mean(axis=(0, 2, 3))
        std = x_train.std(axis=(0, 2, 3))
        norm = lambda x: ((x - mean[:, None, None]) / std[:, None, None]).reshape(len(x), -1)
        position = {c: i for i, c in enumerate(self.classes)}

        def split(x, labels, index):
            y = np.array([position[int(c)] for c in labels], dtype=np.int64)
            return Split(norm(x), y, np.eye(len(self.classes))[y], index)

        train = split(x_train, y_all[train_idx], train_idx)
        test = split(x_test, y_test_all[test_idx], test_idx)
        info = dict(
            data_dir=str(root), classes=list(self.classes), n_train=len(train_idx), n_test=len(test_idx),
            train_class_counts=np.bincount(train.y).tolist(), test_class_counts=np.bincount(test.y).tolist(),
            resize=self.resize, resample="4x4 average pooling" if self.resize == 8 else "average pooling",
            channel_mean=mean.tolist(), channel_std=std.tolist(),
            normalization="per-channel mean/std of the selected training subset after resizing",
            file_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in train_files + test_files},
            train_sha256=_sha256(train.x, train.y), test_sha256=_sha256(test.x, test.y),
        )
        return train, test, info
