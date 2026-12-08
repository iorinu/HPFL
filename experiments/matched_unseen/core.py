"""再現可能な比較runnerの共有ロジック。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path
from collections.abc import Mapping, Sequence

import torch


def canonical_hash(value: object) -> str:
    """canonical JSONのSHA-256を返す。"""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def prediction_fingerprint(predictions: Mapping[str, Sequence[int]]) -> str:
    normalized = {}
    for key, values in predictions.items():
        labels = list(values)
        if any(not isinstance(label, int) or isinstance(label, bool) or label not in range(10) for label in labels):
            raise ValueError(f"invalid predicted label in {key}")
        normalized[str(key)] = labels
    return canonical_hash(normalized)


def require_prediction_fingerprint(predictions: Mapping[str, Sequence[int]], expected: str) -> str:
    actual = prediction_fingerprint(predictions)
    if actual != expected:
        raise ValueError("sample prediction fingerprint mismatch")
    return actual


def require_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(tensor) or not tensor.is_floating_point() and not tensor.is_complex():
        return
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"non-finite value in {name}")


def require_finite_state(state: Mapping[str, torch.Tensor], name: str) -> None:
    for key, value in state.items():
        require_finite(value, f"{name}.{key}")


def configure_deterministic_runtime() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def largest_remainder(probabilities: Sequence[float], total: int) -> list[int]:
    if total < 0 or not probabilities or any(p < 0 or not math.isfinite(p) for p in probabilities):
        raise ValueError("invalid probabilities or total")
    mass = sum(probabilities)
    if mass <= 0:
        raise ValueError("probabilities must have positive sum")
    exact = [p / mass * total for p in probabilities]
    counts = [math.floor(x) for x in exact]
    # 同数の余りはclient ID（配列順）の小さい方を優先する。
    order = sorted(range(len(exact)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def make_schedule(seed: int, rounds: int = 200) -> list[list[int]]:
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    rng = random.Random(seed)
    schedule = []
    for _ in range(rounds):
        clients = list(range(16))
        rng.shuffle(clients)
        schedule.append(sorted(clients[:8]))
    return schedule


def aggregate_states(states: Sequence[tuple[Mapping[str, torch.Tensor], int]]) -> dict[str, torch.Tensor]:
    if not states or any(count <= 0 for _, count in states):
        raise ValueError("states and positive sample counts are required")
    keys = set(states[0][0])
    if any(set(state) != keys for state, _ in states):
        raise ValueError("state keys differ")
    total = sum(count for _, count in states)
    result = {}
    for key in sorted(keys):
        values = [state[key].detach().cpu() for state, _ in states]
        if values[0].is_floating_point() or values[0].is_complex():
            acc = torch.zeros_like(values[0], dtype=torch.float64 if values[0].dtype == torch.float64 else torch.float32)
            for value, count in zip(values, (n for _, n in states)):
                acc.add_(value.to(acc.dtype), alpha=count / total)
            result[key] = acc.to(values[0].dtype)
        else:
            result[key] = torch.stack(values).max(dim=0).values
    return result


class StreamingStateAccumulator:
    """一度に1つのclient stateだけを取り込み、指定device上で加重集約する。"""

    def __init__(self, device: str | torch.device):
        self.device = torch.device(device)
        self._floating: dict[str, torch.Tensor] = {}
        self._integer: dict[str, torch.Tensor] = {}
        self._dtypes: dict[str, torch.dtype] = {}
        self._total = 0

    def add(self, state: Mapping[str, torch.Tensor], sample_count: int) -> None:
        if sample_count <= 0:
            raise ValueError("sample_count must be positive")
        if not state:
            raise ValueError("state cannot be empty")
        if not self._dtypes:
            self._dtypes = {key: value.dtype for key, value in state.items()}
        elif set(state) != set(self._dtypes):
            raise ValueError("state keys differ")
        self._total += sample_count
        for key, source in state.items():
            if source.dtype != self._dtypes[key]:
                raise ValueError(f"state dtype differs for {key}")
            value = source.detach().to(device=self.device)
            if value.is_floating_point() or value.is_complex():
                dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
                if key not in self._floating:
                    self._floating[key] = torch.zeros_like(value, dtype=dtype)
                self._floating[key].add_(value.to(dtype), alpha=sample_count)
            else:
                if key not in self._integer:
                    self._integer[key] = value.clone()
                else:
                    self._integer[key].copy_(torch.maximum(self._integer[key], value))

    def result(self) -> dict[str, torch.Tensor]:
        if self._total <= 0:
            raise ValueError("no client states accumulated")
        output = {}
        for key, dtype in self._dtypes.items():
            if key in self._floating:
                output[key] = (self._floating[key] / self._total).to(dtype)
            else:
                output[key] = self._integer[key]
        return output


def score_windows(features: torch.Tensor, markers: Sequence[torch.Tensor]) -> tuple[int, list[float]]:
    """ラベルを受け取らず、全markerとの既存MMDLossで選択する。"""
    if not markers:
        raise ValueError("at least one marker is required")
    from utils.mmd_loss import MMDLoss

    scorer = MMDLoss()
    scores = [float(scorer(features.cpu(), marker.cpu()).item()) for marker in markers]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("non-finite MMD score")
    return min(range(len(scores)), key=lambda i: (scores[i], i)), scores


def summarize(client_counts: Mapping[int, tuple[int, int]]) -> dict[str, float | int]:
    if not client_counts or any(n <= 0 or correct < 0 or correct > n for correct, n in client_counts.values()):
        raise ValueError("invalid client counts")
    total_correct = sum(correct for correct, _ in client_counts.values())
    total = sum(n for _, n in client_counts.values())
    return {
        "macro_accuracy": sum(correct / n for correct, n in client_counts.values()) / len(client_counts),
        "micro_accuracy": total_correct / total,
        "clients": len(client_counts),
        "samples": total,
        "correct": total_correct,
    }


def load_fedrod_losses(path: str | Path):
    """指定commit由来のloss moduleを実ファイルから読み込む。"""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Fed-RoD loss source is unavailable: {source}")
    spec = importlib.util.spec_from_file_location("matched_unseen_fedrod_losses", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Fed-RoD loss module: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_partition(train_labels: Sequence[int], test_labels: Sequence[int], seed: int = 0,
                    alpha: float = 0.1, max_attempts: int = 1000) -> dict:
    """公式train/testを混ぜず、classごとの共有Dirichlet比率でclientへ配る。"""
    import numpy as np

    if alpha <= 0 or max_attempts <= 0:
        raise ValueError("alpha and max_attempts must be positive")
    train_y = np.asarray(train_labels, dtype=np.int64)
    test_y = np.asarray(test_labels, dtype=np.int64)
    if train_y.ndim != 1 or test_y.ndim != 1 or not len(train_y) or not len(test_y):
        raise ValueError("train/test labels must be nonempty vectors")
    if set(train_y.tolist()) != set(range(10)) or set(test_y.tolist()) != set(range(10)):
        raise ValueError("expected CIFAR-10 labels 0..9 in both official splits")

    for attempt in range(max_attempts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 0xD1A1]))
        probabilities = rng.dirichlet(np.full(20, alpha), size=10)
        parts = {split: [[] for _ in range(20)] for split in ("train", "test")}
        counts = {split: np.zeros((20, 10), dtype=np.int64) for split in parts}
        for split, labels in (("train", train_y), ("test", test_y)):
            for cls in range(10):
                ids = np.flatnonzero(labels == cls)
                rng.shuffle(ids)
                allocation = largest_remainder(probabilities[cls].tolist(), len(ids))
                offset = 0
                for client, amount in enumerate(allocation):
                    parts[split][client].extend(int(i) for i in ids[offset:offset + amount])
                    counts[split][client, cls] = amount
                    offset += amount
        if all(len(parts[s][c]) > 0 for s in parts for c in range(20)) and np.all(counts["train"][:16].sum(axis=0) > 0):
            for split in parts:
                for client in range(20):
                    parts[split][client].sort()
            return {
                "seed": seed, "alpha": alpha, "accepted_attempt": attempt,
                "dataset_sizes": {"train": len(train_y), "test": len(test_y)},
                "probabilities": probabilities.tolist(),
                "indices": parts,
                "counts": {k: v.tolist() for k, v in counts.items()},
                "source_dataset_hashes": {
                    "train_labels": hashlib.sha256(train_y.tobytes()).hexdigest(),
                    "test_labels": hashlib.sha256(test_y.tobytes()).hexdigest(),
                },
            }
    raise RuntimeError(f"no valid partition after {max_attempts} attempts")
