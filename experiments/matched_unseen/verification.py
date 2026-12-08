"""新プロセスでの安全なartifact reloadと独立再評価。"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from experiments.matched_unseen.bundle import _model, check_bundle
from experiments.matched_unseen.core import (
    configure_deterministic_runtime, require_prediction_fingerprint, require_finite,
    require_finite_state, score_windows, summarize,
)
from experiments.matched_unseen.data import make_datasets, validate_dataset_fingerprints


def validate_window_records(windows, expected_counts, *, candidates=16, window_size=128):
    grouped = {int(client): [] for client in expected_counts}
    for row in windows:
        client = row.get("client")
        if not isinstance(client, int) or isinstance(client, bool) or client not in grouped:
            raise ValueError("window references an unexpected client")
        start, count = row.get("start"), row.get("count")
        if (not isinstance(start, int) or isinstance(start, bool)
                or not isinstance(count, int) or isinstance(count, bool)):
            raise ValueError("window start/count must be integers")
        scores = row.get("scores")
        if not isinstance(scores, list) or len(scores) != candidates:
            raise ValueError("window must contain one MMD score per candidate")
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                   for value in scores):
            raise FloatingPointError("window contains non-finite MMD score")
        selected = row.get("selected_head")
        if not isinstance(selected, int) or isinstance(selected, bool) or selected not in range(candidates):
            raise ValueError("invalid selected head id")
        grouped[client].append(row)
    expected_total = 0
    for client, count in expected_counts.items():
        expected_total += count
        rows = grouped[client]
        starts = list(range(0, count, window_size))
        if len(rows) != len(starts):
            raise ValueError(f"window count does not cover client {client}")
        for row, start in zip(rows, starts):
            expected_count = min(window_size, count - start)
            if row.get("start") != start or row.get("count") != expected_count:
                raise ValueError(f"window coverage gap or invalid remainder for client {client}")
    if len(windows) != sum(math.ceil(n / window_size) for n in expected_counts.values()):
        raise ValueError("window list contains duplicate or unexpected windows")
    return expected_total


def validate_artifact_tensors(artifact, bundle, model=None):
    if model is None:
        model = _model()
    reference = model.state_dict()
    shared = artifact.get("shared")
    if not isinstance(shared, dict) or set(shared) != set(reference):
        raise ValueError("saved shared state keys differ from model")
    for key, expected in reference.items():
        value = shared[key]
        if not torch.is_tensor(value) or value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"saved shared tensor metadata mismatch: {key}")
        require_finite(value, f"saved shared.{key}")
    method = artifact.get("method")
    if method == "fedrod":
        personal = artifact.get("personal")
        if not isinstance(personal, dict) or set(personal) != set(range(16)):
            raise ValueError("Fed-RoD P ID set must be 0..15")
        if artifact.get("heads") or artifact.get("markers"):
            raise ValueError("Fed-RoD artifact must not contain HPFL heads/markers")
        for client, state in personal.items():
            _validate_linear_state(state, f"P[{client}]")
    elif method == "hpfl":
        heads, markers = artifact.get("heads"), artifact.get("markers")
        if not isinstance(heads, dict) or set(heads) != set(range(16)):
            raise ValueError("HPFL head ID set must be 0..15")
        if not isinstance(markers, dict) or set(markers) != set(range(16)):
            raise ValueError("HPFL marker ID set must be 0..15")
        if artifact.get("personal"):
            raise ValueError("HPFL artifact must not contain Fed-RoD P heads")
        for client, state in heads.items():
            _validate_linear_state(state, f"head[{client}]")
        for client, marker in markers.items():
            expected_rows = len(bundle["partition"]["indices"]["train"][client])
            if not torch.is_tensor(marker) or marker.device.type != "cpu":
                raise ValueError(f"marker[{client}] must be a CPU tensor")
            if marker.ndim != 2 or marker.shape != (expected_rows, 512) or marker.dtype != torch.float32:
                raise ValueError(f"marker[{client}] shape/dtype differs from train samples")
            require_finite(marker, f"saved marker[{client}]")
    else:
        raise ValueError("unknown saved method")


def _validate_linear_state(state, name):
    if not isinstance(state, dict) or set(state) != {"weight", "bias"}:
        raise ValueError(f"invalid saved linear state: {name}")
    if not all(torch.is_tensor(state[key]) for key in ("weight", "bias")):
        raise ValueError(f"saved linear values must be tensors: {name}")
    if state["weight"].shape != (10, 512) or state["bias"].shape != (10,):
        raise ValueError(f"invalid saved linear shape: {name}")
    if state["weight"].dtype != torch.float32 or state["bias"].dtype != torch.float32:
        raise ValueError(f"invalid saved linear dtype: {name}")
    require_finite_state(state, name)


def _verify_run_impl(bundle_path: str | Path, run_path: str | Path, *, device: str,
                     expected_bundle_hash: str | None) -> dict:
    root, run = Path(bundle_path), Path(run_path)
    bundle = check_bundle(root, expected_bundle_hash)
    train_aug, train_eval, test_eval = make_datasets(
        bundle["dataset_kind"], bundle["config"]["seed"], bundle["config"]["data_root"] or ""
    )
    validate_dataset_fingerprints(
        bundle["dataset_kind"], bundle["dataset_hashes"], train_aug, train_eval, test_eval,
        seed=bundle["config"]["seed"],
    )
    if json.loads((run / "config.json").read_text()) != bundle["config"]:
        raise ValueError("run config differs from trusted bundle")
    run_manifest = json.loads((run / "manifest.json").read_text())
    if run_manifest.get("bundle_hash") != bundle["bundle_hash"] or run_manifest.get("sources") != bundle["sources"]:
        raise ValueError("run manifest fingerprint mismatch")
    completion_path = run / "completion.json"
    completion = json.loads(completion_path.read_text())
    if completion.get("status") != "completed-awaiting-verification":
        raise ValueError("run is not awaiting independent verification")
    artifact = torch.load(run / "final-model.pt", map_location="cpu", weights_only=True)
    if artifact["bundle_hash"] != bundle["bundle_hash"]:
        raise ValueError("artifact bundle hash mismatch")
    if artifact.get("schema") != 1 or not isinstance(artifact.get("pilot"), bool):
        raise ValueError("unsupported artifact schema or population flag")
    if artifact["noise_on_feat"] is not False or artifact["noise_on_test_feat"] is not False or artifact["kappa"] != 0:
        raise ValueError("artifact is not noise-free")
    if artifact["rounds"] != len(artifact["schedule"]) or artifact["schedule"] != bundle["schedule"][:artifact["rounds"]]:
        raise ValueError("artifact schedule/round count mismatch")
    target_rounds = bundle["config"]["rounds"]
    expected_rounds = min(3, target_rounds) if artifact["pilot"] else target_rounds
    if artifact["target_rounds"] != target_rounds or artifact["rounds"] != expected_rounds:
        raise ValueError("pilot/full target round count mismatch")
    if completion.get("rounds") != artifact["rounds"] or completion.get("target_rounds") != target_rounds:
        raise ValueError("completion round metadata mismatch")
    round_records = []
    for line in (run / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "round" in record:
            round_records.append(record)
    if len(round_records) != artifact["rounds"]:
        raise ValueError("progress round count mismatch")
    for index, record in enumerate(round_records):
        if record["round"] != index + 1 or record["clients"] != artifact["schedule"][index]:
            raise ValueError("progress schedule mismatch")
        expected_counts = {str(client): len(bundle["partition"]["indices"]["train"][client])
                           for client in artifact["schedule"][index]}
        if record["counts"] != expected_counts:
            raise ValueError("progress target counts mismatch")
    if artifact["method"] not in {"fedrod", "hpfl"}:
        raise ValueError("unknown method in artifact")
    if completion.get("method") != artifact["method"]:
        raise ValueError("completion method differs from final artifact")
    if completion.get("pilot") is not artifact["pilot"]:
        raise ValueError("pilot/full population metadata mismatch")
    validate_artifact_tensors(artifact, bundle)
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for verification")
    torch.set_num_threads(4)
    configure_deterministic_runtime()
    model = _model().to(device_obj)
    model.load_state_dict(artifact["shared"])
    model.eval()
    heads = {}
    for client, state in artifact["heads"].items():
        head = nn.Linear(512, 10).to(device_obj)
        head.load_state_dict(state)
        head.eval()
        heads[int(client)] = head
    del train_aug, train_eval
    eval_clients = list(range(16)) if artifact["pilot"] else list(range(20))
    actual_per_client, actual_windows, actual_metrics, actual_predictions = {}, [], {}, {}
    routes = ["shared"] if artifact["method"] == "fedrod" else ["shared", "selected"]
    for route in routes:
        counts = {}
        for client in eval_clients:
            loader = DataLoader(Subset(test_eval, bundle["partition"]["indices"]["test"][client]),
                                batch_size=128, shuffle=False, num_workers=0)
            correct, total = 0, 0
            classes = torch.zeros(10, dtype=torch.long)
            client_predictions = []
            with torch.no_grad():
                for images, labels in loader:
                    logits, features = model(images.to(device_obj))
                    require_finite(logits, f"verification logits {route}:{client}")
                    require_finite(features, f"verification features {route}:{client}")
                    if route == "selected":
                        pred_parts = []
                        for within in range(0, len(features), 128):
                            end = min(within + 128, len(features))
                            index, scores = score_windows(features[within:end].cpu(),
                                                          [artifact["markers"][c] for c in range(16)])
                            if len(scores) != 16:
                                raise ValueError("independent MMD did not score all 16 heads")
                            if not all(math.isfinite(score) for score in scores):
                                raise FloatingPointError("independent MMD score is non-finite")
                            pred_parts.append(heads[index](features[within:end]).argmax(1).cpu())
                            actual_windows.append({"client": client, "start": total + within,
                                                   "count": end - within, "selected_head": index,
                                                   "scores": scores})
                        prediction = torch.cat(pred_parts) if pred_parts else torch.empty(0, dtype=torch.long)
                    else:
                        prediction = logits.argmax(1).cpu()
                    correct += int((prediction == labels).sum())
                    client_predictions.extend(int(value) for value in prediction.tolist())
                    total += len(labels)
                    classes += torch.bincount(labels, minlength=10)
            counts[client] = (correct, total)
            actual_per_client[f"{route}:{client}"] = {
                "n": total, "correct": correct, "accuracy": correct / total, "classes": classes.tolist()
            }
            actual_predictions[f"{route}:{client}"] = client_predictions
        actual_metrics[f"{route}:train"] = summarize({c: v for c, v in counts.items() if c < 16})
        if not artifact["pilot"]:
            actual_metrics[f"{route}:unseen"] = summarize({c: v for c, v in counts.items() if c >= 16})
    expected = json.loads((run / "result.json").read_text())
    if (expected.get("method") != artifact["method"]
            or expected.get("bundle_hash") != bundle["bundle_hash"]
            or expected.get("rounds") != artifact["rounds"]
            or expected.get("target_rounds") != target_rounds
            or expected.get("pilot") is not artifact["pilot"]):
        raise ValueError("result/final metadata mismatch")
    expected_population = list(range(16)) if artifact["pilot"] else list(range(20))
    expected_routes = ["shared"] if artifact["method"] == "fedrod" else ["shared", "selected"]
    expected_per_client_keys = {f"{route}:{client}" for route in expected_routes for client in expected_population}
    if set(actual_per_client) != expected_per_client_keys or set(expected["per_client"]) != expected_per_client_keys:
        raise ValueError("per-client evaluation population mismatch")
    if actual_metrics != expected["metrics"] or actual_per_client != expected["per_client"]:
        raise ValueError("independent prediction metrics differ from published result")
    fingerprint = require_prediction_fingerprint(actual_predictions, artifact.get("predictions_sha256", ""))
    require_prediction_fingerprint(actual_predictions, expected.get("predictions_sha256", ""))
    if artifact["method"] == "hpfl":
        published_windows = artifact["windows"]
        if expected.get("windows") != published_windows:
            raise ValueError("result and final artifact window records differ")
        window_counts = {client: len(bundle["partition"]["indices"]["test"][client])
                         for client in eval_clients}
        validate_window_records(actual_windows, window_counts)
        validate_window_records(published_windows, window_counts)
        if len(actual_windows) != len(published_windows):
            raise ValueError("independent MMD window count differs")
        for observed, published in zip(actual_windows, published_windows):
            if any(observed[key] != published[key] for key in ("client", "start", "count", "selected_head")):
                raise ValueError("independent MMD selection differs")
            if len(observed["scores"]) != 16 or len(published["scores"]) != 16:
                raise ValueError("MMD score count must be exactly 16")
            if not all(math.isfinite(value) for value in published["scores"]):
                raise FloatingPointError("published MMD score is non-finite")
            if not all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                       for a, b in zip(observed["scores"], published["scores"])):
                raise ValueError("independent MMD score differs")
    elif artifact.get("windows") or expected.get("windows"):
        raise ValueError("Fed-RoD artifact/result must not contain MMD windows")
    report = {"status": "verified", "bundle_hash": bundle["bundle_hash"],
              "method": artifact["method"], "rounds": artifact["rounds"],
              "predictions_recomputed": True, "mmd_recomputed": artifact["method"] == "hpfl",
              "predictions_sha256": fingerprint,
              "metrics": actual_metrics, "verified_unix": time.time()}
    (run / "verification.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    completion.update({"status": "verified", "verification": "verification.json"})
    completion_path.write_text(json.dumps(completion, sort_keys=True, indent=2) + "\n")
    return report


def verify_run(bundle_path: str | Path, run_path: str | Path, *, device: str = "cuda",
               expected_bundle_hash: str | None = None) -> dict:
    run = Path(run_path)
    try:
        return _verify_run_impl(bundle_path, run, device=device, expected_bundle_hash=expected_bundle_hash)
    except BaseException as error:
        if (run / "completion.json").is_file():
            previous = json.loads((run / "completion.json").read_text())
            if previous.get("status") != "completed-awaiting-verification":
                raise
            failed = {"status": "failed", "phase": "verification",
                      "reason": f"{type(error).__name__}: {error}"}
            (run / "verification.json").write_text(json.dumps(failed, sort_keys=True, indent=2) + "\n")
            (run / "completion.json").write_text(json.dumps(failed, sort_keys=True, indent=2) + "\n")
        raise
