"""共通shared学習と最終評価。モデルstateは常駐1個＋逐次集約器で処理する。"""

from __future__ import annotations

import json
import math
import os
import random
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from experiments.matched_unseen.bundle import _model, check_bundle
from experiments.matched_unseen.core import (
    StreamingStateAccumulator, configure_deterministic_runtime, load_fedrod_losses,
    prediction_fingerprint, require_finite, require_finite_state,
    score_windows, summarize,
)
from experiments.matched_unseen.data import make_datasets, deterministic_seed, validate_dataset_fingerprints


def _deadline(start: float, max_wall_seconds: float | None):
    if max_wall_seconds is not None and time.monotonic() - start >= max_wall_seconds:
        raise TimeoutError("maximum wall time reached at safe boundary")


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _task_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_finite_gradients(module: nn.Module, name: str) -> None:
    for parameter_name, parameter in module.named_parameters():
        if parameter.grad is not None:
            require_finite(parameter.grad, f"{name}.grad.{parameter_name}")


def initialize_fedrod_personal_heads(seed: int, device: str | torch.device) -> dict[int, nn.Linear]:
    heads = {}
    for client in range(16):
        client_seed = deterministic_seed(seed, 0, client, 91)
        # Pの独立初期化はfork_rngで囲み、後続augmentation用のglobal RNGを進めない。
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(client_seed)
            head = nn.Linear(512, 10)
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(head.bias)
        heads[client] = head.to(device)
    return heads


def train_hpfl_heads(model: nn.Module, train_aug, train_ids, *, seed: int,
                     device: str | torch.device, round_index: int = 0,
                     deadline_args=None) -> dict[int, nn.Linear]:
    """train augmentationでheadだけを1epoch更新し、shared/BNを固定する。"""
    device_obj = torch.device(device)
    model.eval()
    model.zero_grad(set_to_none=True)
    heads = {}
    for client in range(16):
        if deadline_args is not None:
            _deadline(*deadline_args)
        task_seed = deterministic_seed(seed, round_index, client, 21)
        _task_seed(task_seed)
        head = nn.Linear(model.linear.in_features, model.linear.out_features).to(device_obj)
        head.load_state_dict({key: value.detach().clone() for key, value in model.linear.state_dict().items()})
        head.train()
        optimizer = torch.optim.SGD(head.parameters(), lr=0.1, momentum=0.0, weight_decay=1e-4)
        loader = DataLoader(Subset(train_aug, train_ids[client]), batch_size=128, shuffle=True,
                            num_workers=0, generator=torch.Generator().manual_seed(task_seed))
        for images, labels in loader:
            if deadline_args is not None:
                _deadline(*deadline_args)
            model.eval()
            with torch.no_grad():
                shared_logits, features = model(images.to(device_obj))
            require_finite(shared_logits, f"HPFL frozen shared logits client={client}")
            require_finite(features, f"HPFL head features client={client}")
            optimizer.zero_grad(set_to_none=True)
            logits = head(features)
            require_finite(logits, f"HPFL head logits client={client}")
            loss = nn.functional.cross_entropy(logits, labels.to(device_obj))
            require_finite(loss, f"HPFL head loss client={client}")
            loss.backward()
            for name, parameter in head.named_parameters():
                if parameter.grad is not None:
                    require_finite(parameter.grad, f"HPFL head gradient {client}.{name}")
            optimizer.step()
            require_finite_state(head.state_dict(), f"HPFL head update client={client}")
        head.eval()
        heads[client] = head
    model.eval()
    model.zero_grad(set_to_none=True)
    return heads


def build_markers(model: nn.Module, train_eval, train_ids, *, device: str | torch.device,
                  deadline_args=None) -> dict[int, torch.Tensor]:
    """全train sampleのeval transform featureを圧縮せずCPU markerにする。"""
    device_obj = torch.device(device)
    model.eval()
    markers = {}
    for client in range(16):
        if deadline_args is not None:
            _deadline(*deadline_args)
        loader = DataLoader(Subset(train_eval, train_ids[client]), batch_size=128,
                            shuffle=False, num_workers=0)
        feature_parts = []
        with torch.no_grad():
            for images, _labels in loader:
                if deadline_args is not None:
                    _deadline(*deadline_args)
                _, features = model(images.to(device_obj))
                require_finite(features, f"HPFL marker feature client={client}")
                feature_parts.append(features.detach().cpu())
        if not feature_parts:
            raise ValueError(f"empty marker for client {client}")
        markers[client] = torch.cat(feature_parts, dim=0)
        require_finite(markers[client], f"HPFL marker client={client}")
    return markers


def _atomic_torch_save(value, destination: Path):
    fd, temp_name = tempfile.mkstemp(prefix="pending-", suffix=".pt", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(value, temp_name)
        # hard-link作成は既存destinationを置換しない。
        os.link(temp_name, destination)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def _atomic_json(value, destination: Path):
    temporary = destination.with_name("." + destination.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(temporary, destination)


def train_run(bundle_path: str | Path, output: str | Path, *, method: str,
              device: str = "cuda", rounds: int | None = None,
              max_wall_seconds: float | None = None, pilot: bool = False,
              expected_bundle_hash: str | None = None) -> dict:
    if method not in {"fedrod", "hpfl"}:
        raise ValueError("method must be fedrod or hpfl")
    if rounds is not None and (not isinstance(rounds, int) or isinstance(rounds, bool)):
        raise ValueError("rounds must be an integer")
    if pilot and rounds is not None:
        raise ValueError("pilot fixes the round count to the first 3 rounds")
    if max_wall_seconds is not None and (
        not isinstance(max_wall_seconds, (int, float)) or isinstance(max_wall_seconds, bool)
        or not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0
    ):
        raise ValueError("max_wall_seconds must be finite and positive")
    bundle = check_bundle(bundle_path, expected_bundle_hash)
    if bundle["dataset_kind"] == "real" and device != "cuda":
        raise ValueError("real-data training is frozen to CUDA")
    if bundle["dataset_kind"] == "real" and not pilot and rounds not in (None, bundle["config"]["rounds"]):
        raise ValueError("real training must use the frozen target round count; use pilot for 3 rounds")
    if not pilot and rounds not in (None, bundle["config"]["rounds"]):
        raise ValueError("training round count must equal the bundle target; set it during prepare")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    run = Path(output).resolve()
    run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    deadline_args = (start, max_wall_seconds)
    status = "running"
    _atomic_json({"status": status, "method": method, "started_unix": time.time()}, run / "completion.json")
    metrics_path = run / "metrics.jsonl"
    try:
        _atomic_json(bundle["config"], run / "config.json")
        _atomic_json({"bundle_hash": bundle["bundle_hash"], "dataset_kind": bundle["dataset_kind"],
                      "sources": bundle["sources"], "dataset_hashes": bundle["dataset_hashes"],
                      "initial_shared_sha256": bundle["initial_shared_sha256"]}, run / "manifest.json")
        selected_rounds = min(3, bundle["config"]["rounds"]) if pilot else (bundle["config"]["rounds"] if rounds is None else rounds)
        if selected_rounds <= 0 or selected_rounds > bundle["config"]["rounds"]:
            raise ValueError("round count must be within the frozen schedule")
        torch.set_num_threads(4)
        device_obj = torch.device(device)
        configure_deterministic_runtime()
        train_aug, train_eval, test_eval = make_datasets(
            bundle["dataset_kind"], bundle["config"]["seed"], bundle["config"]["data_root"] or ""
        )
        validate_dataset_fingerprints(
            bundle["dataset_kind"], bundle["dataset_hashes"], train_aug, train_eval, test_eval,
            seed=bundle["config"]["seed"],
        )
        model = _model().to(device_obj)
        initial = torch.load(Path(bundle_path) / "initial-shared.pt", map_location="cpu", weights_only=True)
        require_finite_state(initial, "initial shared")
        model.load_state_dict(initial)
        global_state = {key: value.detach().to(device_obj).clone() for key, value in initial.items()}
        model.train()
        train_ids = bundle["partition"]["indices"]["train"]
        train_labels = train_aug.labels if hasattr(train_aug, "labels") else train_aug.targets
        loss_module = load_fedrod_losses(bundle["sources"]["fedrod_loss_path"]) if method == "fedrod" else None
        personal = initialize_fedrod_personal_heads(bundle["config"]["seed"], device_obj) if method == "fedrod" else {}
        _sync_cuda(device_obj)
        shared_start = time.monotonic()
        with metrics_path.open("w") as metrics:
            for round_index, clients in enumerate(bundle["schedule"][:selected_rounds]):
                _deadline(*deadline_args)
                _sync_cuda(device_obj)
                round_start = time.monotonic()
                accumulator = StreamingStateAccumulator(device_obj)
                sample_counts = {}
                loss_sum, batch_total = 0.0, 0
                for client in clients:
                    _deadline(*deadline_args)
                    ids = train_ids[client]
                    task_seed = deterministic_seed(bundle["config"]["seed"], round_index, client, 11)
                    _task_seed(task_seed)
                    loader = DataLoader(Subset(train_aug, ids), batch_size=128, shuffle=True,
                                        num_workers=0, generator=torch.Generator().manual_seed(
                                            task_seed))
                    model.load_state_dict(global_state)
                    model.train()
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.0, weight_decay=1e-4)
                    if method == "fedrod":
                        optimizer.add_param_group({"params": personal[client].parameters()})
                    local_class_counts = torch.bincount(torch.as_tensor([train_labels[i] for i in ids]), minlength=10).to(device_obj)
                    for images, labels in loader:
                        images, labels = images.to(device_obj), labels.to(device_obj)
                        optimizer.zero_grad(set_to_none=True)
                        logits, features = model(images)
                        require_finite(logits, f"shared logits round={round_index} client={client}")
                        require_finite(features, f"shared features round={round_index} client={client}")
                        if method == "fedrod":
                            brm = loss_module.balanced_softmax_loss(logits, labels, local_class_counts)
                            require_finite(brm, "Fed-RoD BRM loss")
                            brm.backward()
                            erm = loss_module.personal_loss(logits, features, personal[client], labels)
                            require_finite(erm, "Fed-RoD personal ERM loss")
                            erm.backward()
                            loss = brm + erm
                        else:
                            loss = nn.functional.cross_entropy(logits, labels)
                            loss.backward()
                        require_finite(loss, f"shared loss round={round_index} client={client}")
                        _require_finite_gradients(model, "shared model")
                        if method == "fedrod":
                            _require_finite_gradients(personal[client], "Fed-RoD P")
                        optimizer.step()
                        require_finite_state(model.state_dict(), "shared update")
                        if method == "fedrod":
                            require_finite_state(personal[client].state_dict(), "Fed-RoD P update")
                        loss_sum += float(loss.detach())
                        batch_total += 1
                    sample_counts[client] = len(ids)
                    # addはその場でaccumulatorへ反映し、次clientの学習でmodelを上書きする。
                    accumulator.add(model.state_dict(), len(ids))
                global_state = accumulator.result()
                del accumulator
                require_finite_state(global_state, "aggregated shared state")
                model.load_state_dict(global_state)
                _sync_cuda(device_obj)
                record = {"round": round_index + 1, "clients": clients, "counts": sample_counts,
                          "elapsed": time.monotonic() - round_start,
                          "loss": loss_sum / max(batch_total, 1),
                          "cuda_allocated": torch.cuda.memory_allocated(device_obj) if device_obj.type == "cuda" else None,
                          "cuda_reserved": torch.cuda.memory_reserved(device_obj) if device_obj.type == "cuda" else None,
                          "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
                metrics.write(json.dumps(record) + "\n")
                metrics.flush()

        _deadline(*deadline_args)
        _sync_cuda(device_obj)
        phase_times = {"shared_training": time.monotonic() - shared_start}
        heads, markers = {}, {}
        if method == "hpfl":
            _sync_cuda(device_obj)
            phase_start = time.monotonic()
            heads = train_hpfl_heads(model, train_aug, train_ids, seed=bundle["config"]["seed"],
                                     device=device_obj, round_index=selected_rounds - 1,
                                     deadline_args=deadline_args)
            _sync_cuda(device_obj)
            phase_times["head_training"] = time.monotonic() - phase_start

            _sync_cuda(device_obj)
            marker_start = time.monotonic()
            markers = build_markers(model, train_eval, train_ids, device=device_obj,
                                    deadline_args=deadline_args)
            _sync_cuda(device_obj)
            phase_times["marker_creation"] = time.monotonic() - marker_start

        _sync_cuda(device_obj)
        eval_start = time.monotonic()
        mmd_elapsed = 0.0
        eval_ids = list(range(16)) if pilot else list(range(20))
        eval_summary, per_client, windows, predictions = {}, {}, [], {}
        for route in (["shared"] if method == "fedrod" else ["shared", "selected"]):
            counts = {}
            for client in eval_ids:
                _deadline(*deadline_args)
                dataset = test_eval if client < 20 else None
                client_ids = bundle["partition"]["indices"]["test"][client]
                loader = DataLoader(Subset(dataset, client_ids), batch_size=128, shuffle=False, num_workers=0)
                model.eval()
                correct, total = 0, 0
                class_counts_client = torch.zeros(10, dtype=torch.long)
                client_predictions = []
                for images, labels in loader:
                    _deadline(*deadline_args)
                    with torch.no_grad():
                        logits, features = model(images.to(device_obj))
                        require_finite(logits, f"evaluation logits client={client}")
                        require_finite(features, f"evaluation features client={client}")
                        if method == "hpfl" and route == "selected":
                            predicted = []
                            for start_index in range(0, len(features), 128):
                                _deadline(*deadline_args)
                                end_index = min(start_index + 128, len(features))
                                window = features[start_index:end_index].detach().cpu()
                                mmd_start = time.monotonic()
                                selected, scores = score_windows(window, [markers[index] for index in range(16)])
                                mmd_elapsed += time.monotonic() - mmd_start
                                if len(scores) != 16:
                                    raise ValueError("MMD must score all 16 candidate heads")
                                if not all(np.isfinite(score) for score in scores):
                                    raise FloatingPointError("non-finite MMD window score")
                                selected_head = heads[selected]
                                selected_logits = selected_head(features[start_index:end_index])
                                require_finite(selected_logits, "selected HPFL logits")
                                prediction = selected_logits.argmax(1).cpu()
                                predicted.append(prediction)
                                windows.append({"client": client, "start": total + start_index,
                                                "count": end_index - start_index, "selected_head": selected,
                                                "scores": scores})
                            prediction = torch.cat(predicted) if predicted else torch.empty(0, dtype=torch.long)
                        else:
                            prediction = logits.argmax(1).cpu()
                    correct += int((prediction == labels).sum())
                    client_predictions.extend(int(value) for value in prediction.tolist())
                    total += len(labels)
                    class_counts_client += torch.bincount(labels, minlength=10)
                counts[client] = (correct, total)
                predictions[f"{route}:{client}"] = client_predictions
                per_client[f"{route}:{client}"] = {
                    "n": total, "correct": correct, "accuracy": correct / total,
                    "classes": class_counts_client.tolist(),
                }
            eval_summary[f"{route}:train"] = summarize({c: v for c, v in counts.items() if c < 16})
            if not pilot:
                eval_summary[f"{route}:unseen"] = summarize({c: v for c, v in counts.items() if c >= 16})
        _sync_cuda(device_obj)
        phase_times["mmd_selection"] = mmd_elapsed if method == "hpfl" else None
        phase_times["evaluation"] = max(0.0, time.monotonic() - eval_start - mmd_elapsed)
        with metrics_path.open("a") as metrics:
            metrics.write(json.dumps({"phase_times": phase_times, "evaluation": eval_summary}) + "\n")
            metrics.flush()

        _sync_cuda(device_obj)
        publish_start = time.monotonic()
        prediction_sha256 = prediction_fingerprint(predictions)
        require_finite_state(global_state, "final shared state")
        for client, state in personal.items():
            require_finite_state(state.state_dict(), f"final P[{client}]")
        for client, head in heads.items():
            require_finite_state(head.state_dict(), f"final HPFL head[{client}]")
        for client, marker in markers.items():
            require_finite(marker, f"final marker[{client}]")
        artifacts = {"schema": 1, "method": method, "bundle_hash": bundle["bundle_hash"],
                     "rounds": selected_rounds, "target_rounds": bundle["config"]["rounds"],
                     "schedule": bundle["schedule"][:selected_rounds],
                     "noise_on_feat": False, "noise_on_test_feat": False, "kappa": 0,
                     "shared": {k: v.detach().cpu() for k, v in global_state.items()},
                     "personal": {c: {k: v.detach().cpu() for k, v in p.state_dict().items()} for c, p in personal.items()},
                     "heads": {c: {k: v.detach().cpu() for k, v in head.state_dict().items()} for c, head in heads.items()},
                      "markers": markers, "metrics": eval_summary, "per_client": per_client, "windows": windows,
                      "predictions_sha256": prediction_sha256,
                      "phase_times": phase_times, "pilot": pilot}
        final_path = run / "final-model.pt"
        result = {"method": method, "rounds": selected_rounds, "target_rounds": bundle["config"]["rounds"],
                  "bundle_hash": bundle["bundle_hash"],
                  "pilot": pilot, "metrics": eval_summary, "per_client": per_client, "windows": windows,
                  "predictions_sha256": prediction_sha256, "phase_times": phase_times}
        _atomic_json(result, run / "result.json")
        _atomic_torch_save(artifacts, final_path)
        _sync_cuda(device_obj)
        phase_times["publish"] = time.monotonic() - publish_start
        result["phase_times"] = phase_times
        _atomic_json(result, run / "result.json")
        with metrics_path.open("a") as metrics:
            metrics.write(json.dumps({"phase": "publication_complete", "phase_times": phase_times}) + "\n")
            metrics.flush()
        status = "completed-awaiting-verification"
        _atomic_json({"status": status, "method": method, "rounds": selected_rounds,
                      "target_rounds": bundle["config"]["rounds"], "pilot": pilot,
                      "phase_times": phase_times}, run / "completion.json")
        return result
    except BaseException as error:
        (run / "final-model.pt").unlink(missing_ok=True)
        failed_status = "interrupted" if isinstance(error, (TimeoutError, KeyboardInterrupt)) else "failed"
        _atomic_json({"status": failed_status, "method": method,
                      "reason": f"{type(error).__name__}: {error}"}, run / "completion.json")
        raise
