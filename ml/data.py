"""CIFAR-10 loading, deterministic sharding, and batch sampling.

Images stay as uint8 in memory (about 150 MB for the training set) and are
normalized per batch. Loading needs only numpy and torch, not torchvision.
"""

import hashlib
import pickle
import shutil
import tarfile
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
TRAIN_BATCHES = tuple(f"data_batch_{i}" for i in range(1, 6))
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


class Dataset:
    """Images as uint8 (N, 3, 32, 32) and labels as int64 (N,)."""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def subset(self, indices):
        indices = torch.as_tensor(indices, dtype=torch.long)
        return Dataset(self.images[indices], self.labels[indices])


def _md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_cifar10(root="data"):
    root = Path(root)
    folder = root / "cifar-10-batches-py"
    if folder.exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Downloading CIFAR-10 to {archive} ...")
        urllib.request.urlretrieve(CIFAR_URL, archive)
    if _md5(archive) != CIFAR_MD5:
        archive.unlink()
        raise RuntimeError("CIFAR-10 archive checksum mismatch; deleted it, try again")
    # Copy only the known batch files. The packaged Python 3.11 on the worker
    # image does not support tarfile's extraction filter.
    with TemporaryDirectory(dir=root) as staging, tarfile.open(archive) as tar:
        staged_folder = Path(staging) / folder.name
        staged_folder.mkdir()
        for name in (*TRAIN_BATCHES, "test_batch"):
            member = tar.getmember(f"{folder.name}/{name}")
            if not member.isfile():
                raise RuntimeError(f"CIFAR-10 batch is not a regular file: {name}")
            with tar.extractfile(member) as source, (staged_folder / name).open("wb") as target:
                shutil.copyfileobj(source, target)

        # Publish the cache only after all batches are ready.
        try:
            staged_folder.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
    return folder


def _read_batches(folder, names):
    images, labels = [], []
    for name in names:
        with open(folder / name, "rb") as handle:
            # Official CIFAR-10 python format is pickled; the archive was MD5-verified above.
            batch = pickle.load(handle, encoding="bytes")
        images.append(batch[b"data"])
        labels.extend(batch[b"labels"])
    images = np.concatenate(images).reshape(-1, 3, 32, 32)
    return Dataset(torch.from_numpy(images), torch.tensor(labels, dtype=torch.long))


def load_cifar10(root="data"):
    folder = download_cifar10(root)
    train = _read_batches(folder, TRAIN_BATCHES)
    test = _read_batches(folder, ["test_batch"])
    return train, test


def synthetic_dataset(n=512, seed=0, num_classes=10):
    """Tiny learnable fake dataset for tests: the label sets the brightness of one channel."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, num_classes, (n,), generator=generator)
    images = torch.randint(0, 60, (n, 3, 32, 32), generator=generator, dtype=torch.uint8)
    images[:, labels % 3] = 0
    images[torch.arange(n), labels % 3] += (labels * 20).to(torch.uint8).view(-1, 1, 1)
    return Dataset(images, labels)


def shard_indices(labels, num_shards, seed=0, mode="iid", alpha=0.5):
    """Split example indices into disjoint shards, one per worker.

    iid:       shuffle and deal out evenly.
    dirichlet: non-IID; each class is split across shards with Dirichlet(alpha)
               proportions. Smaller alpha means more skew.
    The same (labels, num_shards, seed, mode, alpha) always gives the same shards.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    if mode == "iid":
        order = rng.permutation(len(labels))
        return [np.sort(part) for part in np.array_split(order, num_shards)]
    if mode != "dirichlet":
        raise ValueError(f"unknown shard mode {mode!r}")
    shards = [[] for _ in range(num_shards)]
    for cls in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == cls))
        proportions = rng.dirichlet(np.full(num_shards, alpha))
        cuts = (np.cumsum(proportions)[:-1] * len(members)).astype(int)
        for shard, part in zip(shards, np.split(members, cuts)):
            shard.extend(part.tolist())
    return [np.sort(np.array(shard, dtype=np.int64)) for shard in shards]


def to_float(images):
    return (images.float() / 255.0 - MEAN) / STD


def augment(batch, generator):
    """Random horizontal flip plus random 4-pixel-padded crop (one shift per batch)."""
    flip = torch.rand(batch.shape[0], generator=generator) < 0.5
    batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(3), batch)
    dx, dy = torch.randint(-4, 5, (2,), generator=generator).tolist()
    padded = torch.nn.functional.pad(batch, (4, 4, 4, 4))
    return padded[:, :, 4 + dy:36 + dy, 4 + dx:36 + dx]


def batch_stream(dataset, batch_size, generator, train=True):
    """Endless stream of (x, y) batches, reshuffled each pass, driven by `generator`."""
    while True:
        order = torch.randperm(len(dataset), generator=generator)
        for start in range(0, len(order) - batch_size + 1, batch_size):
            idx = order[start:start + batch_size]
            x = to_float(dataset.images[idx])
            if train:
                x = augment(x, generator)
            yield x, dataset.labels[idx]
