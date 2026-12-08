"""実/合成CIFAR互換データと固定前処理。"""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class TensorImages(Dataset):
    def __init__(self, split: str, labels, seed: int, transform=None):
        self.split, self.labels, self.seed, self.transform = split, np.asarray(labels), seed, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # 各サンプル独立生成で、DataLoader順序によらず画像内容を固定する。
        generator = torch.Generator().manual_seed(self.seed + index + (0 if self.split == "train" else 10**9))
        image = torch.rand((3, 32, 32), generator=generator)
        image = transforms.ToPILImage()(image)
        if self.transform:
            image = self.transform(image)
        return image, int(self.labels[index])


class ArrayImages(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        return (self.transform(image) if self.transform else image), int(self.labels[index])


def make_datasets(kind: str, seed: int, data_root: str):
    if kind == "synthetic":
        train_y = np.repeat(np.arange(10), 100)
        test_y = np.repeat(np.arange(10), 50)
        return TensorImages("train", train_y, seed, train_transform()), TensorImages("train", train_y, seed, eval_transform()), TensorImages("test", test_y, seed, eval_transform())
    from torchvision.datasets import CIFAR10

    train = CIFAR10(root=data_root, train=True, download=False)
    test = CIFAR10(root=data_root, train=False, download=False)
    return ArrayImages(train.data, train.targets, train_transform()), ArrayImages(train.data, train.targets, eval_transform()), ArrayImages(test.data, test.targets, eval_transform())


def validate_dataset_fingerprints(kind: str, hashes: dict, train_aug, train_eval, test_eval,
                                  *, seed: int | None = None) -> None:
    """open済みdatasetの実配列を照合し、検証後も同一objectを継続使用する。"""
    if kind == "real":
        if not all(isinstance(dataset, ArrayImages) for dataset in (train_aug, train_eval, test_eval)):
            raise ValueError("real CIFAR datasets must expose their loaded arrays")
        if train_aug.images is not train_eval.images or train_aug.labels is not train_eval.labels:
            raise ValueError("train augmentation/evaluation datasets do not share source arrays")
        if train_aug.images is test_eval.images or train_aug.labels is test_eval.labels:
            raise ValueError("official train and test arrays must remain separate")
        arrays = {
            "train_data": train_aug.images,
            "train_labels": train_aug.labels,
            "test_data": test_eval.images,
            "test_labels": test_eval.labels,
        }
        expected_keys = set(arrays)
    elif kind == "synthetic":
        if not all(isinstance(dataset, TensorImages) for dataset in (train_aug, train_eval, test_eval)):
            raise ValueError("synthetic datasets must preserve the seeded TensorImages generator")
        if (train_aug.split != "train" or train_eval.split != "train" or test_eval.split != "test"
                or train_aug.seed != train_eval.seed or train_aug.seed != test_eval.seed):
            raise ValueError("synthetic split/seed generation mismatch")
        if seed is not None and train_aug.seed != seed:
            raise ValueError("synthetic dataset seed differs from bundle")
        if train_aug.labels is not train_eval.labels:
            raise ValueError("synthetic train transforms do not share label source")
        arrays = {"train_labels": train_aug.labels, "test_labels": test_eval.labels}
        expected_keys = set(arrays) | {"synthetic_images"}
        if hashes.get("synthetic_images") != "generated-by-seed-purpose-v1":
            raise ValueError("synthetic image generation fingerprint mismatch")
    else:
        raise ValueError("unknown dataset kind")

    if set(hashes) != expected_keys:
        raise ValueError("dataset fingerprint fields differ")
    for key, array in arrays.items():
        actual = hashlib.sha256(np.asarray(array).tobytes()).hexdigest()
        if actual != hashes[key]:
            raise ValueError(f"dataset fingerprint mismatch: {key}")


def deterministic_seed(seed: int, round_index: int, client: int, phase: int) -> int:
    return (seed * 1_000_003 + round_index * 10_007 + client * 101 + phase) % (2**32)
