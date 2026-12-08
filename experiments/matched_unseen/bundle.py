"""入力固定bundleの作成と監査。"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import platform
import tempfile
import ctypes
import errno
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from experiments.matched_unseen.core import build_partition, canonical_hash, make_schedule
from model.cv.resnet_v2 import ResNet18

DEFAULT_LOSS_SOURCE = Path("/home/iori/src/github.com/iorinu/fedrod-kernel7-1kkq9o7x/src/fedrod/losses.py")
DEFAULT_DATA_ROOT = Path("/home/iori/src/github.com/iorinu/HPFL/.local-data/cifar10")
CONFIG = {
    "dataset": "CIFAR10", "clients": 20, "train_clients": 16, "unseen_clients": [16, 17, 18, 19],
    "alpha": 0.1, "seed": 0, "rounds": 200, "pilot_rounds": 3, "local_epochs": 1,
    "batch_size": 128, "lr": 0.1, "momentum": 0.0, "weight_decay": 0.0001,
    "noise_on_feat": False, "noise_on_test_feat": False, "kappa": 0,
    "window_size": 128, "marker_transform": "test-normalize-only", "pretrained": False,
    "normalization": {"mean": [0.4914, 0.4822, 0.4465], "std": [0.2470, 0.2435, 0.2616]},
}
_RUNNER_FILES = (
    "experiments/matched_unseen/__init__.py", "experiments/matched_unseen/core.py",
    "experiments/matched_unseen/bundle.py",
    "experiments/matched_unseen/data.py", "experiments/matched_unseen/training.py",
    "experiments/matched_unseen/verification.py", "experiments/matched_unseen/cli.py",
    "experiments/matched_unseen/lifecycle.py", "flake.nix", "flake.lock",
)


def _validate_config(config: dict) -> None:
    allowed = set(CONFIG) | {"dataset_kind", "data_root", "feature_dim"}
    if not isinstance(config, dict) or set(config) != allowed:
        raise ValueError("configuration keys do not match the frozen schema")
    if config["dataset_kind"] not in {"real", "synthetic"}:
        raise ValueError("invalid dataset scope")
    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ValueError("seed must be an integer")
    if not isinstance(config["rounds"], int) or isinstance(config["rounds"], bool) or config["rounds"] <= 0:
        raise ValueError("rounds must be a positive integer")
    for key in ("alpha", "lr", "momentum", "weight_decay"):
        value = config[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f"{key} must be finite numeric")
    if config["alpha"] <= 0 or config["lr"] <= 0 or config["momentum"] < 0 or config["weight_decay"] < 0:
        raise ValueError("invalid optimizer or partition scope")
    for key, expected in CONFIG.items():
        if key not in {"seed", "rounds"} and config[key] != expected:
            raise ValueError(f"frozen config differs: {key}")
    if config["feature_dim"] != 512:
        raise ValueError("feature_dim must be 512")
    for key in ("clients", "train_clients", "pilot_rounds", "local_epochs", "batch_size", "window_size", "feature_dim"):
        if not isinstance(config[key], int) or isinstance(config[key], bool):
            raise ValueError(f"{key} must be an integer")
    for key in ("noise_on_feat", "noise_on_test_feat", "pretrained"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be boolean")
    if not isinstance(config["kappa"], int) or isinstance(config["kappa"], bool):
        raise ValueError("kappa must be an integer")
    normalization = config["normalization"]
    if not isinstance(normalization, dict) or set(normalization) != {"mean", "std"}:
        raise ValueError("invalid normalization structure")
    for key in ("mean", "std"):
        values = normalization[key]
        if (not isinstance(values, list) or len(values) != 3
                or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                       or not np.isfinite(value) for value in values)):
            raise ValueError(f"normalization.{key} must contain three finite numbers")
    if config["dataset_kind"] == "real" and (
        not isinstance(config["data_root"], str) or not config["data_root"]
        or not Path(config["data_root"]).is_absolute()
    ):
        raise ValueError("real data root is required")
    if config["dataset_kind"] == "synthetic" and config["data_root"] is not None:
        raise ValueError("synthetic bundle cannot name a real data root")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(path: Path) -> str:
    repository = path.parents[2]
    return subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()


def _publish_directory_noreplace(staging: Path, target: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    result = renameat2(-100, os.fsencode(staging), -100, os.fsencode(target), 1)
    if result != 0:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(target)
        raise OSError(code, os.strerror(code), str(target))


def _model():
    args = SimpleNamespace(model_out_feature=True, model_out_feature_layer="last")
    return ResNet18(args, num_classes=10)


def _synthetic_labels(split: str) -> np.ndarray:
    per_class = 100 if split == "train" else 50
    return np.repeat(np.arange(10, dtype=np.int64), per_class)


def prepare_bundle(output: str | Path, *, kind: str, seed: int = 0, rounds: int = 200,
                   data_root: str | Path = DEFAULT_DATA_ROOT,
                   loss_source: str | Path = DEFAULT_LOSS_SOURCE) -> dict:
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(target)
    if kind not in {"real", "synthetic"}:
        raise ValueError("kind must be exactly 'real' or 'synthetic'")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    loss_path = Path(loss_source)
    if not loss_path.is_file():
        raise FileNotFoundError(f"Fed-RoD loss source unavailable: {loss_path}")

    if kind == "real":
        root = Path(data_root)
        train = CIFAR10(root=str(root), train=True, download=False)
        test = CIFAR10(root=str(root), train=False, download=False)
        train_labels, test_labels = np.asarray(train.targets), np.asarray(test.targets)
        dataset_hashes = {
            "train_data": hashlib.sha256(np.asarray(train.data).tobytes()).hexdigest(),
            "train_labels": hashlib.sha256(train_labels.tobytes()).hexdigest(),
            "test_data": hashlib.sha256(np.asarray(test.data).tobytes()).hexdigest(),
            "test_labels": hashlib.sha256(test_labels.tobytes()).hexdigest(),
        }
    else:
        train_labels, test_labels = _synthetic_labels("train"), _synthetic_labels("test")
        dataset_hashes = {
            "train_labels": hashlib.sha256(train_labels.tobytes()).hexdigest(),
            "test_labels": hashlib.sha256(test_labels.tobytes()).hexdigest(),
            "synthetic_images": "generated-by-seed-purpose-v1",
        }
    partition = build_partition(train_labels, test_labels, seed=seed)
    schedule = make_schedule(seed + 0x5CED, rounds)

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".matched-bundle-", dir=target.parent))
    try:
        torch.manual_seed(seed)
        model = _model()
        initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        initial_path = staging / "initial-shared.pt"
        torch.save(initial, initial_path)
        config = {**CONFIG, "seed": seed, "rounds": rounds, "dataset_kind": kind,
                  "data_root": str(Path(data_root).resolve()) if kind == "real" else None,
                  "feature_dim": 512}
        _validate_config(config)
        fedrod_init_path = loss_path.parent / "models.py"
        sources = {
            "hpfl_model_path": str(Path("model/cv/resnet_v2.py").resolve()),
            "hpfl_model_sha256": _sha_file(Path("model/cv/resnet_v2.py")),
            "mmd_path": str(Path("utils/mmd_loss.py").resolve()),
            "mmd_sha256": _sha_file(Path("utils/mmd_loss.py")),
            "fedrod_loss_path": str(loss_path), "fedrod_loss_sha256": _sha_file(loss_path),
            "fedrod_model_init_path": str(fedrod_init_path),
            "fedrod_model_init_sha256": _sha_file(fedrod_init_path),
            "fedrod_commit": "9355d9b9b7eff92299e696d322f3615215123063",
            "fedrod_head": _git_head(loss_path),
            "runner_commit": subprocess.check_output(
                ["git", "-C", str(Path("model/cv/resnet_v2.py").resolve().parents[2]), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "runner_files": {name: _sha_file(Path(name)) for name in _RUNNER_FILES},
        }
        if sources["fedrod_head"] != sources["fedrod_commit"]:
            raise ValueError("Fed-RoD loss source worktree is not at the frozen commit")
        payload = {
            "schema": 1, "dataset_kind": kind, "config": config,
            "partition": partition, "schedule": schedule,
            "seed_derivations": {
                "partition": {"root": seed, "purpose": "cifar-dirichlet-v1"},
                "schedule_seed": seed + 0x5CED,
                "shared_initialization_seed": seed,
                "augmentation": "(seed*1000003 + round*10007 + client*101 + phase) mod 2^32",
                "fedrod_p_seed_phase": 91, "hpfl_head_loader_phase": 21,
            },
            "dataset_hashes": dataset_hashes,
            "initial_shared_sha256": _sha_file(initial_path), "sources": sources,
            "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "cuda": torch.version.cuda},
        }
        digest = canonical_hash(payload)
        payload["bundle_hash"] = digest
        (staging / "bundle.json").write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        (staging / "config.json").write_text(json.dumps(config, sort_keys=True, indent=2) + "\n")
        (staging / "schedule.json").write_text(json.dumps(schedule, separators=(",", ":")) + "\n")
        (staging / "partition.json").write_text(json.dumps(partition, separators=(",", ":")) + "\n")
        _publish_directory_noreplace(staging, target)
        return payload
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def check_bundle(path: str | Path, expected_hash: str | None = None) -> dict:
    root = Path(path)
    payload = json.loads((root / "bundle.json").read_text())
    claimed = payload.pop("bundle_hash", None)
    actual = canonical_hash(payload)
    if claimed != actual:
        raise ValueError("bundle hash mismatch")
    if expected_hash is not None and claimed != expected_hash:
        raise ValueError("bundle hash differs from externally trusted hash")
    payload["bundle_hash"] = claimed
    if payload.get("dataset_kind") != payload.get("config", {}).get("dataset_kind"):
        raise ValueError("bundle/config dataset scope mismatch")
    _validate_config(payload["config"])
    if payload["config"]["noise_on_feat"] is not False or payload["config"]["noise_on_test_feat"] is not False or payload["config"]["kappa"] != 0:
        raise ValueError("bundle violates noise-free condition")
    if _sha_file(root / "initial-shared.pt") != payload["initial_shared_sha256"]:
        raise ValueError("initial shared state hash mismatch")
    for source_key, hash_key in (("hpfl_model_path", "hpfl_model_sha256"),
                                 ("mmd_path", "mmd_sha256"),
                                 ("fedrod_loss_path", "fedrod_loss_sha256"),
                                 ("fedrod_model_init_path", "fedrod_model_init_sha256")):
        source = Path(payload["sources"][source_key])
        if not source.is_file() or _sha_file(source) != payload["sources"][hash_key]:
            raise ValueError(f"source hash mismatch: {source_key}")
    if set(payload["sources"]["runner_files"]) != set(_RUNNER_FILES):
        raise ValueError("source fingerprint file set differs from the frozen scope")
    for name, expected_digest in payload["sources"]["runner_files"].items():
        source = Path(name)
        if not source.is_file() or _sha_file(source) != expected_digest:
            raise ValueError(f"runner source hash mismatch: {name}")
    loss_path = Path(payload["sources"]["fedrod_loss_path"])
    if _git_head(loss_path) != payload["sources"]["fedrod_commit"]:
        raise ValueError("Fed-RoD source HEAD differs from recorded commit")
    initial = torch.load(root / "initial-shared.pt", map_location="cpu", weights_only=True)
    reference = _model().state_dict()
    if set(initial) != set(reference) or any(initial[key].shape != reference[key].shape for key in initial):
        raise ValueError("initial shared model structure mismatch")
    for filename, expected in (("config.json", payload["config"]),
                               ("schedule.json", payload["schedule"]),
                               ("partition.json", payload["partition"])):
        if json.loads((root / filename).read_text()) != expected:
            raise ValueError(f"bundle hash/reference mismatch: {filename}")
    if len(payload["schedule"]) != payload["config"]["rounds"]:
        raise ValueError("schedule length mismatch")
    for row in payload["schedule"]:
        if len(row) != 8 or len(set(row)) != 8 or any(client not in range(16) for client in row):
            raise ValueError("invalid round schedule")
    partition = payload["partition"]
    for split in ("train", "test"):
        flattened = [index for client in partition["indices"][split] for index in client]
        if len(flattened) != len(set(flattened)):
            raise ValueError(f"duplicate {split} indices")
        if sorted(flattened) != list(range(partition["dataset_sizes"][split])):
            raise ValueError(f"{split} indices do not cover the official split")
        if any(not partition["indices"][split][client] for client in range(20)):
            raise ValueError(f"empty {split} client shard")
    if any(not any(partition["counts"]["train"][client][cls] for client in range(16)) for cls in range(10)):
        raise ValueError("participating train clients do not cover all classes")
    if payload["dataset_kind"] == "real":
        train_data = CIFAR10(root=payload["config"]["data_root"], train=True, download=False)
        test_data = CIFAR10(root=payload["config"]["data_root"], train=False, download=False)
        labels_by_split = {"train": np.asarray(train_data.targets), "test": np.asarray(test_data.targets)}
        current_hashes = {
            "train_data": hashlib.sha256(np.asarray(train_data.data).tobytes()).hexdigest(),
            "train_labels": hashlib.sha256(labels_by_split["train"].tobytes()).hexdigest(),
            "test_data": hashlib.sha256(np.asarray(test_data.data).tobytes()).hexdigest(),
            "test_labels": hashlib.sha256(labels_by_split["test"].tobytes()).hexdigest(),
        }
    else:
        labels_by_split = {"train": _synthetic_labels("train"), "test": _synthetic_labels("test")}
        current_hashes = {
            "train_labels": hashlib.sha256(labels_by_split["train"].tobytes()).hexdigest(),
            "test_labels": hashlib.sha256(labels_by_split["test"].tobytes()).hexdigest(),
            "synthetic_images": "generated-by-seed-purpose-v1",
        }
    if current_hashes != payload["dataset_hashes"]:
        raise ValueError("source dataset fingerprint mismatch")
    regenerated = build_partition(labels_by_split["train"], labels_by_split["test"],
                                  seed=payload["config"]["seed"], alpha=payload["config"]["alpha"])
    if regenerated != partition:
        raise ValueError("partition does not reproduce from frozen seed/algorithm")
    if make_schedule(payload["config"]["seed"] + 0x5CED, payload["config"]["rounds"]) != payload["schedule"]:
        raise ValueError("schedule does not reproduce from frozen seed")
    for split, labels in labels_by_split.items():
        for client, ids in enumerate(partition["indices"][split]):
            observed = np.bincount(labels[ids], minlength=10).tolist()
            if observed != partition["counts"][split][client]:
                raise ValueError(f"{split} class-count audit failed for client {client}")
    return payload
