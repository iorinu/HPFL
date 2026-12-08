#!/usr/bin/env python3
"""共通未参加比較を一件ずつ安全に実行し、結果を直ちに記録するcontroller。"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

METHODS = ("fedrod", "hpfl")
SCIENCE_FILES = ("core.py", "bundle.py", "data.py", "training.py", "verification.py", "cli.py", "lifecycle.py")
ENVIRONMENT = {
    "WANDB_MODE": "disabled", "WANDB_DISABLED": "true", "PYTHONNOUSERSITE": "1",
    "LD_LIBRARY_PATH": "/usr/lib/wsl/lib", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
GIB = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def timestamp() -> str:
    return dt.datetime.now().astimezone().isoformat()


def validate_args(args: argparse.Namespace) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_bundle_hash):
        raise ValueError("--expected-bundle-hash must be a 64-digit SHA-256")
    if not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0:
        raise ValueError("--max-wall-seconds must be finite and positive")
    for name in ("worktree", "bundle", "output", "records_root"):
        path = Path(getattr(args, name)).resolve()
        setattr(args, name, str(path))
    if not Path(args.worktree).is_dir() or not Path(args.bundle).is_dir():
        raise ValueError("--worktree and --bundle must be existing directories")
    if Path(args.output).exists():
        raise FileExistsError(f"output already exists: {args.output}")
    if args.stage == "main" and not args.eta_report:
        raise ValueError("--eta-report is required for main")
    if args.eta_report:
        args.eta_report = str(Path(args.eta_report).resolve())


def _run_readonly(argv: list[str], cwd: Path, env: dict[str, str], timeout: float = 20) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout, check=False)


def check_bundle(args: argparse.Namespace, env: dict[str, str]) -> dict:
    cli = [args.python, "-m", "experiments.matched_unseen.cli", "check", "--bundle", args.bundle,
           "--bundle-hash", args.expected_bundle_hash]
    result = _run_readonly(cli, Path(args.worktree), env)
    if result.returncode != 0:
        raise RuntimeError(f"native bundle check failed ({result.returncode}): {result.stderr[-1000:]}")
    value = json.loads(result.stdout)
    if value.get("bundle_hash") != args.expected_bundle_hash or value.get("config", {}).get("rounds") != 200:
        raise ValueError("trusted bundle hash/target rounds mismatch")
    if value.get("dataset_kind") != "real":
        raise ValueError("matched unseen controller requires a real CIFAR-10 bundle")
    _strict_config(value["config"])
    return value


def _strict_config(config: dict) -> None:
    expected = {"clients": 20, "train_clients": 16, "unseen_clients": [16, 17, 18, 19],
                "seed": 0, "rounds": 200, "local_epochs": 1, "batch_size": 128,
                "noise_on_feat": False, "noise_on_test_feat": False, "kappa": 0}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"bundle config violates fixed comparison condition: {key}")


def _finite_number(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"invalid finite {label}")
    return float(value)


def estimate_pilot(run: Path, manifest: dict, target_rounds: int = 200, *, result: dict | None = None) -> dict:
    """metricsとpartitionから、main総所要時間を保守的に見積もる。"""
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    rounds = [r for r in metrics if "round" in r]
    if len(rounds) != 3 or [r.get("round") for r in rounds] != [1, 2, 3]:
        raise ValueError("pilot ETA requires exactly three measured rounds")
    partition = manifest.get("partition") or manifest.get("bundle", {}).get("partition")
    if not isinstance(partition, dict):
        partition = manifest.get("partition_manifest")
    # native run manifestにはpartitionがないため、bundle.jsonは呼び出し側で付与する。
    if not isinstance(partition, dict):
        raise ValueError("ETA requires bundle partition counts")
    sizes = partition.get("indices", {}).get("train")
    tests = partition.get("indices", {}).get("test")
    if not isinstance(sizes, list) or len(sizes) != 20 or not isinstance(tests, list) or len(tests) != 20:
        raise ValueError("ETA requires 20-client train/test partition indexes")
    schedule = manifest.get("schedule")
    if not isinstance(schedule, list) or len(schedule) != target_rounds:
        raise ValueError("ETA requires frozen full target schedule")
    scheduled_samples = 0
    sample_seconds = []
    step_seconds = []
    for row_index, row in enumerate(rounds):
        counts = row.get("counts")
        if not isinstance(counts, dict) or not counts:
            raise ValueError("missing measured sample counts")
        index = row["round"] - 1
        if row.get("clients") != schedule[index]:
            raise ValueError("measured pilot clients differ from frozen schedule")
        if set(counts) != {str(c) for c in row.get("clients", [])}:
            raise ValueError("measured sample count keys differ from participating clients")
        samples = sum(_finite_number(n, "sample count", positive=True) for n in counts.values())
        if any(int(counts[str(c)]) != len(sizes[c]) for c in row.get("clients", [])):
            raise ValueError("observed train counts differ from frozen partition")
        elapsed = _finite_number(row.get("elapsed"), "round elapsed", positive=True)
        steps = sum(math.ceil(int(counts[str(c)]) / 128) for c in row["clients"])
        if steps < 1:
            raise ValueError("invalid observed step count")
        if row_index > 0:
            sample_seconds.append(elapsed / samples)
            step_seconds.append(elapsed / steps)
        scheduled_samples += int(samples)
    if not sample_seconds or not step_seconds:
        raise ValueError("ETA has no post-warmup measured round")
    full_samples = sum(len(sizes[c]) for clients in schedule for c in clients)
    full_steps = sum(math.ceil(len(sizes[c]) / 128) for clients in schedule for c in clients)
    train_seconds = max(max(sample_seconds) * full_samples, max(step_seconds) * full_steps)
    phase_record = next((r for r in reversed(metrics) if "phase_times" in r), None)
    if phase_record is None:
        raise ValueError("missing measured phase_times")
    phases = phase_record["phase_times"]
    if not isinstance(phases, dict) or not phases:
        raise ValueError("missing phase times")
    method = (result or {}).get("method")
    if method not in METHODS:
        raise ValueError("pilot ETA requires native method identity")
    required_phases = {"shared_training", "evaluation", "publish", "mmd_selection"}
    if method == "hpfl":
        required_phases.update({"head_training", "marker_creation"})
    if not required_phases.issubset(phases):
        raise ValueError(f"pilot ETA lacks required {method} phases: {sorted(required_phases - phases.keys())}")
    # Native evaluationはMMDを差し引いた値なので、両方を独立したphaseとして扱う。
    phase_seconds = {}
    for key, value in phases.items():
        if value is None and key == "mmd_selection" and method == "fedrod":
            phase_seconds[key] = None
        else:
            phase_seconds[key] = _finite_number(value, f"phase {key}")
    test_counts = [len(x) for x in tests]
    seen_windows = sum(math.ceil(n / 128) for n in test_counts[:16])
    all_windows = sum(math.ceil(n / 128) for n in test_counts)
    scale = max(all_windows / max(seen_windows, 1), sum(test_counts) / max(sum(test_counts[:16]), 1))
    eval_key = next((k for k in phase_seconds if "evaluation" in k), None)
    verification = _finite_number(manifest.get("verification_seconds"), "measured verification duration", positive=True)
    if eval_key is None:
        raise ValueError("pilot ETA lacks measured evaluation duration")
    fixed = sum(v for k, v in phase_seconds.items() if k not in {"shared_training", eval_key, "mmd_selection", "selection"})
    projected_eval = phase_seconds[eval_key] * scale
    projected_mmd = (phase_seconds["mmd_selection"] or 0.0) * scale
    projected_verify = verification * scale
    shared_elapsed = phase_seconds.get("shared_training")
    if shared_elapsed is None:
        raise ValueError("pilot ETA lacks measured shared_training phase")
    setup = max(0.0, _finite_number(shared_elapsed, "shared_training duration") - sum(
        _finite_number(row.get("elapsed"), "round elapsed", positive=True) for row in rounds))
    reserved_bytes = [_finite_number(row.get("cuda_reserved"), "cuda reserved memory") for row in rounds]
    peak_reserved_mib = math.ceil(max(reserved_bytes) / (1024 * 1024))
    base = train_seconds + fixed + projected_eval + projected_mmd + projected_verify + setup
    recording_reserve = 300.0
    reserve = max(600.0, base * 0.25)
    total = base + reserve + recording_reserve
    return {"basis_rounds": 3, "measured_train_samples": scheduled_samples,
            "projected_train_samples": full_samples, "projected_train_steps": full_steps,
            "train_seconds_sample_projection": max(sample_seconds) * full_samples,
            "train_seconds_step_projection": max(step_seconds) * full_steps,
            "projected_train_seconds": train_seconds, "phase_seconds": phase_seconds,
             "eval_window_scale": scale, "projected_eval_seconds": projected_eval,
             "projected_mmd_selection_seconds": projected_mmd,
            "projected_independent_verify_seconds": projected_verify,
            "projected_fixed_seconds": fixed, "setup_seconds": setup, "startup_io_residual_seconds": setup,
            "pilot_reserved_peak_mib": peak_reserved_mib,
            "safety_reserve_seconds": reserve, "recording_fixed_reserve_seconds": recording_reserve,
            "projected_total_seconds": total,
            "projected_minutes": total / 60, "gate_limit_seconds": 21600}


def read_host_memory() -> dict:
    powershell = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    command = "$m=Get-CimInstance Win32_OperatingSystem; Write-Output ($m.FreePhysicalMemory.ToString() + ',' + $m.FreeVirtualMemory.ToString())"
    proc = subprocess.run([str(powershell), "-NoProfile", "-Command", command], text=True, capture_output=True,
                          timeout=10, check=False)
    if proc.returncode:
        raise RuntimeError(f"Windows memory query failed ({proc.returncode})")
    match = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*", proc.stdout)
    if not match:
        raise ValueError("Windows memory query returned invalid KiB values")
    return {"free_physical_kib": int(match.group(1)), "free_virtual_kib": int(match.group(2))}


def read_gpu() -> dict:
    proc = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                           "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10, check=False)
    if proc.returncode:
        raise RuntimeError(f"GPU query failed ({proc.returncode})")
    devices = []
    for line in proc.stdout.splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) != 4 or any(not x.isdigit() for x in fields):
            raise ValueError("GPU query returned invalid values")
        total, used, free, util = map(int, fields)
        devices.append({"total_mib": total, "used_mib": used, "free_mib": free, "utilization_percent": util})
    if not devices:
        raise ValueError("GPU query returned no devices")
    return {"scope": "all devices; includes other processes", "devices": devices}


class ResourceGuard:
    def __init__(self, path: Path, stage: str, pilot_peak_mib: int = 0):
        self.path, self.stage, self.pilot_peak_mib = path, stage, pilot_peak_mib
        self.stop = threading.Event()
        self.failure: str | None = None
        self.low_count = 0
        self.error_count = 0
        self.first = True

    def sample(self) -> None:
        now = timestamp()
        record: dict = {"time": now}
        try:
            mem, gpu = read_host_memory(), read_gpu()
            record["host_memory"] = mem
            record["gpu"] = gpu
            floor = 2 * 1024 * 1024
            is_low = mem["free_physical_kib"] < floor or mem["free_virtual_kib"] < floor
            self.low_count = self.low_count + 1 if is_low else 0
            self.error_count = 0
            gpu_floor = 2048 if self.stage == "pilot" else self.pilot_peak_mib + 512
            if self.first and (mem["free_physical_kib"] < floor or mem["free_virtual_kib"] < floor):
                self.failure = "initial Windows memory below 2 GiB"
            if self.first and gpu["devices"][0]["free_mib"] < gpu_floor:
                self.failure = "initial GPU free memory below required reserve"
            if self.low_count >= 3 or mem["free_physical_kib"] < 512 * 1024 or mem["free_virtual_kib"] < 512 * 1024:
                self.failure = "Windows free memory safety threshold exceeded"
        except Exception as exc:
            self.error_count += 1
            record["error"] = f"{type(exc).__name__}: {exc}"
            if self.first or self.error_count >= 3:
                self.failure = "resource query failed"
        self.first = False
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        if self.failure:
            self.stop.set()

    def run(self) -> None:
        while not self.stop.wait(15):
            self.sample()


def _event(path: Path, **event: object) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time": timestamp(), **event}, ensure_ascii=False, sort_keys=True) + "\n")


def _proc_stat(pid: int) -> dict | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        tail = raw[raw.rfind(")") + 2:].split()
        return {"state": tail[0], "pgrp": int(tail[2]), "session": int(tail[3]),
                "starttime": int(tail[19])}
    except (OSError, ValueError, IndexError):
        return None


def _owned_group_members(group_id: int, session_id: int) -> list[int]:
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        stat = _proc_stat(int(entry.name))
        if stat and stat["pgrp"] == group_id and stat["session"] == session_id and stat["state"] not in {"Z", "X"}:
            members.append(int(entry.name))
    return members


def _terminate_group(proc: subprocess.Popen, grace: float = 10) -> None:
    owner = getattr(proc, "_controller_owner", None)
    if owner is None:
        owner = _proc_stat(proc.pid)
    if owner is None or owner["pgrp"] != proc.pid or owner["session"] != proc.pid:
        raise RuntimeError(f"cannot establish owned process-group identity for {proc.pid}")
    leader_now = _proc_stat(proc.pid)
    if leader_now is not None and leader_now["starttime"] != owner["starttime"]:
        raise RuntimeError(f"process identity changed for owned group {proc.pid}")
    members = _owned_group_members(proc.pid, proc.pid)
    if not members:
        proc.wait()
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    until = time.monotonic() + grace
    while time.monotonic() < until and _owned_group_members(proc.pid, proc.pid):
        time.sleep(0.05)
    if _owned_group_members(proc.pid, proc.pid):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    kill_deadline = time.monotonic() + 5
    while time.monotonic() < kill_deadline and _owned_group_members(proc.pid, proc.pid):
        time.sleep(0.05)
    proc.wait()
    survivors = _owned_group_members(proc.pid, proc.pid)
    if survivors:
        raise RuntimeError(f"owned process group {proc.pid} survived termination: {survivors}")


class ControllerSignal(BaseException):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"received signal {signum}")


def run_child(argv: list[str], *, cwd: Path, env: dict[str, str], run_dir: Path, events: Path,
              guard: ResourceGuard, deadline: float, label: str) -> int:
    out = err = None
    proc = None
    started = timestamp()
    monotonic_started = time.monotonic()
    try:
        out = (run_dir / f"{label}.stdout.log").open("wb")
        err = (run_dir / f"{label}.stderr.log").open("wb")
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=out, stderr=err, start_new_session=True)
        owner = _proc_stat(proc.pid)
        if owner is None or owner["pgrp"] != proc.pid or owner["session"] != proc.pid:
            raise RuntimeError("could not establish child process-group identity")
        proc._controller_owner = owner
        _event(events, action="start", label=label, pid=proc.pid, start_identity=owner,
               argv=argv, cwd=str(cwd), started_at=started)
        while proc.poll() is None:
            if guard.failure:
                raise RuntimeError(guard.failure)
            if time.monotonic() >= deadline:
                raise TimeoutError("batch maximum wall time reached")
            time.sleep(min(0.25, max(0.01, deadline - time.monotonic())))
        code = proc.returncode
        # Leaderのexit後にdescendantが残った場合も、owned groupを停止してから次へ進む。
        if _owned_group_members(proc.pid, proc.pid):
            _terminate_group(proc)
            raise RuntimeError(f"child {label} exited with surviving descendants")
        _event(events, action="end", label=label, pid=proc.pid, exit_code=code, ended_at=timestamp(),
               elapsed_seconds=time.monotonic() - monotonic_started)
        return code
    except BaseException as exc:
        if proc is not None:
            _terminate_group(proc)
            try:
                _event(events, action="stopped", label=label, pid=proc.pid, exit_code=proc.returncode,
                       reason=f"{type(exc).__name__}: {exc}", ended_at=timestamp())
            except OSError:
                pass
        else:
            try:
                _event(events, action="spawn-failed", label=label, argv=argv, cwd=str(cwd),
                       reason=f"{type(exc).__name__}: {exc}", ended_at=timestamp())
            except OSError:
                pass
        raise
    finally:
        if out is not None:
            out.close()
        if err is not None:
            err.close()


def _validate_run(run: Path, method: str, rounds: int, target: int, bundle_hash: str,
                  expected_sources: dict, pilot: bool) -> dict:
    completion = json_read(run / "completion.json")
    verification = json_read(run / "verification.json")
    result = json_read(run / "result.json")
    if completion.get("status") != "verified" or verification.get("status") != "verified":
        raise ValueError("native completion/verification status is not verified")
    manifest = json_read(run / "manifest.json")
    if manifest.get("bundle_hash") != bundle_hash or manifest.get("sources") != expected_sources:
        raise ValueError("native manifest source/bundle identity mismatch")
    if verification.get("bundle_hash") != bundle_hash or result.get("bundle_hash") != bundle_hash:
        raise ValueError("native verified result bundle identity mismatch")
    if any(payload.get("method") != method for payload in (completion, verification, result)):
        raise ValueError("native method identity mismatch")
    if result.get("rounds") != rounds or result.get("target_rounds") != target or result.get("pilot") is not pilot:
        raise ValueError("native round metadata mismatch")
    if verification.get("rounds") != rounds:
        raise ValueError("native verification round mismatch")
    return result


def native_train_argv(python: str, stage: str, bundle: Path, bundle_hash: str, run: Path,
                      method: str, seconds: float) -> list[str]:
    return [python, "-m", "experiments.matched_unseen.cli", "pilot" if stage == "pilot" else "train",
            "--bundle", str(bundle), "--bundle-hash", bundle_hash, "--output", str(run),
            "--method", method, "--device", "cuda", "--max-wall-seconds", f"{seconds:.6f}"]


def native_verify_argv(python: str, bundle: Path, bundle_hash: str, run: Path) -> list[str]:
    return [python, "-m", "experiments.matched_unseen.cli", "verify", "--bundle", str(bundle),
            "--bundle-hash", bundle_hash, "--run", str(run), "--device", "cuda"]


def _eta_gate(args: argparse.Namespace, bundle: dict, env: dict[str, str], output: Path,
              events: Path, guard: ResourceGuard, deadline: float) -> dict:
    report = json_read(Path(args.eta_report))
    if report.get("bundle_hash") != args.expected_bundle_hash:
        raise ValueError("ETA report trusted bundle hash mismatch")
    if report.get("target_rounds") != 200:
        raise ValueError("ETA report target rounds mismatch")
    if report.get("source_identity") != bundle.get("sources"):
        raise ValueError("ETA report source identity mismatch")
    estimates = report.get("methods")
    if not isinstance(estimates, dict) or set(estimates) != set(METHODS):
        raise ValueError("ETA report requires both methods")
    total = 0.0
    summary_path = Path(report.get("batch_summary_path", ""))
    if not summary_path.is_file():
        raise ValueError("ETA pilot batch summary is missing")
    summary = json_read(summary_path)
    if summary.get("stage") != "pilot" or summary.get("status") != "pilot_pair_completed" or summary.get("succeeded") != 2 or summary.get("pilot_pair_completed") is not True or summary.get("full_paired_completion") is not False:
        raise ValueError("ETA pilot batch summary is not a completed pilot pair")
    outcomes = {item.get("method"): item for item in summary.get("outcomes", []) if isinstance(item, dict)}
    for method in METHODS:
        item = estimates[method]
        if item.get("pilot_verified") is not True or item.get("pilot_bundle_hash") != args.expected_bundle_hash:
            raise ValueError(f"{method} pilot is not verified against trusted bundle")
        if item.get("target_rounds") != 200:
            raise ValueError(f"{method} pilot target rounds mismatch")
        if item.get("source_identity") != bundle.get("sources"):
            raise ValueError(f"{method} pilot source identity mismatch")
        outcome = outcomes.get(method, {})
        if (outcome.get("status") != "verified" or outcome.get("recorded") is not True or
                outcome.get("stage") != "pilot" or outcome.get("pilot") is not True or
                outcome.get("completed_rounds") != 3 or outcome.get("target_rounds") != 200):
            raise ValueError(f"{method} pilot is not recorded")
        for key in ("completion_path", "verification_path", "result_path", "manifest_path", "record_path", "summary_path"):
            path = Path(item.get(key, ""))
            if not path.is_file():
                raise ValueError(f"{method} pilot evidence missing: {key}")
        completion, verification, result = (json_read(Path(item[key])) for key in
            ("completion_path", "verification_path", "result_path"))
        manifest = json_read(Path(item["manifest_path"]))
        hashes = item.get("evidence_file_hashes", {})
        for key in ("completion_path", "verification_path", "result_path", "manifest_path"):
            if hashes.get(key) != sha256(Path(item[key])):
                raise ValueError(f"{method} pilot stored native file hash mismatch: {key}")
        if manifest.get("bundle_hash") != args.expected_bundle_hash or manifest.get("sources") != bundle.get("sources"):
            raise ValueError(f"{method} pilot manifest source identity mismatch")
        native = (completion, verification, result)
        if any(value.get("method") != method or value.get("pilot") is not True or
               value.get("rounds") != 3 or value.get("target_rounds") != 200 or
               value.get("bundle_hash") != args.expected_bundle_hash for value in native):
            raise ValueError(f"{method} pilot native identity mismatch")
        record_summary_path = Path(item["summary_path"])
        record_summary = json_read(record_summary_path)
        if (completion.get("status") != "verified" or verification.get("status") != "verified" or
                result.get("status", "verified") != "verified" or
                verification.get("metrics") != result.get("metrics") or
                record_summary.get("status") != "verified" or record_summary.get("method") != method or
                record_summary.get("stage") != "pilot" or record_summary.get("rounds") != 3 or
                record_summary.get("target_rounds") != 200 or record_summary.get("bundle_hash") != args.expected_bundle_hash or
                record_summary.get("source_identity") != bundle.get("sources") or
                record_summary.get("metrics") != result.get("metrics") or
                item.get("summary_sha256") != sha256(record_summary_path) or
                item.get("record_sha256") != sha256(Path(item["record_path"])) or
                outcome.get("summary_sha256") != sha256(record_summary_path) or
                outcome.get("record_sha256") != sha256(Path(item["record_path"])) or
                outcome.get("record_path") != item.get("record_path") or
                outcome.get("summary_path") != item.get("summary_path")):
            raise ValueError(f"{method} pilot evidence readback mismatch")
        expected_evidence = record_summary.get("original_sources", {})
        for source_path, identity in expected_evidence.items():
            source = Path(source_path)
            if (not source.is_file() or source.stat().st_size != identity.get("bytes") or
                    sha256(source) != identity.get("sha256")):
                raise ValueError(f"{method} pilot source file changed: {source_path}")
        total += _finite_number(item.get("projected_total_seconds"), f"{method} projected total", positive=True)
    if total > 21600:
        raise ValueError("main ETA exceeds six-hour prelaunch gate")
    write_json(output / "eta-gate.json", {"methods_total_seconds": total, "limit_seconds": 21600,
                 "report": str(args.eta_report), "bundle_hash": args.expected_bundle_hash})
    return report


def run_batch(args: argparse.Namespace) -> int:
    validate_args(args)
    batch_started_monotonic = time.monotonic()
    deadline = batch_started_monotonic + args.max_wall_seconds
    worktree, bundle_path, output = Path(args.worktree), Path(args.bundle), Path(args.output)
    env = os.environ.copy()
    env.update(ENVIRONMENT)
    # environment全体は出力しない。
    bundle = check_bundle(args, env)
    output.mkdir(parents=True, exist_ok=False)
    start = timestamp()
    batch_date = dt.datetime.now().astimezone().date().isoformat()
    batch_id = uuid.uuid4().hex[:12]
    events = output / "events.jsonl"
    _event(events, action="batch-start", date=batch_date, run_id=batch_id, stage=args.stage,
           bundle_hash=args.expected_bundle_hash, controller_sha256=sha256(Path(__file__).resolve()))
    science_hashes = {name: sha256(worktree / "experiments/matched_unseen" / name) for name in SCIENCE_FILES}
    write_json(output / "identity.json", {"bundle_hash": args.expected_bundle_hash, "source_identity": bundle.get("sources"),
                 "controller_sha256": sha256(Path(__file__).resolve()), "native_scientific_files": science_hashes,
                 "started_at": start, "date": batch_date, "run_id": batch_id})
    guard = ResourceGuard(output / "resource.jsonl", args.stage)
    eta_report = None
    if args.stage == "main":
        try:
            eta_report = _eta_gate(args, bundle, env, output, events, guard, deadline)
            guard.pilot_peak_mib = max(_finite_number(eta_report["methods"][m].get("pilot_reserved_peak_mib"),
                                                       f"{m} pilot reserved peak") for m in METHODS)
        except Exception as exc:
            write_json(output / "batch-summary.json", {"status": "failed", "reason": str(exc), "requested": 2,
                        "succeeded": 0, "full_paired_completion": False})
            return 2
    guard.sample()
    if guard.failure:
        write_json(output / "batch-summary.json", {"status": "interrupted", "reason": guard.failure,
                    "requested": 2, "succeeded": 0, "full_paired_completion": False})
        return 2
    monitor = threading.Thread(target=guard.run, daemon=True)
    monitor.start()
    outcomes = []
    succeeded = 0
    try:
        for method in METHODS:
            if guard.failure:
                raise RuntimeError(guard.failure)
            # 前methodの検証済み結果を即時に記録できた場合のみ次を許可する。
            run_id = uuid.uuid4().hex[:8]
            phase_codes = {}
            active_phase = "precheck"
            native_root = output / "native" / method
            native_root.mkdir(parents=True, exist_ok=False)
            run_dir = native_root / "run"
            prepared = record_run_state(args, method, batch_date, run_id, run_dir, bundle, start,
                             state="running", phase="precheck", evidence_root=output,
                             exit_codes={})
            if not prepared:
                raise RuntimeError(f"{method} could not persist its running record")
            actual = worktree / "experiments/matched_unseen" / "cli.py"
            if sha256(actual) != science_hashes["cli.py"]:
                raise RuntimeError("native scientific source changed during run")
            # source closureを変更していないことを各段階前にtrusted native checkで確認。
            check_cmd = [args.python, "-m", "experiments.matched_unseen.cli", "check", "--bundle", str(bundle_path),
                         "--bundle-hash", args.expected_bundle_hash]
            phase_codes = {}
            active_phase = "precheck"
            code = run_child(check_cmd, cwd=worktree, env=env, run_dir=native_root, events=events, guard=guard,
                             deadline=deadline, label=f"{method}-precheck")
            phase_codes["precheck"] = code
            if code:
                raise RuntimeError(f"{method} precheck failed with exit {code}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("no wall time remains")
            pilot = args.stage == "pilot"
            rounds = 3 if pilot else 200
            active_phase = "train"
            argv = native_train_argv(args.python, args.stage, bundle_path, args.expected_bundle_hash,
                                     run_dir, method, remaining)
            code = run_child(argv, cwd=worktree, env=env, run_dir=native_root, events=events, guard=guard,
                             deadline=deadline, label=f"{method}-train")
            phase_codes["train"] = code
            if code != 0:
                raise RuntimeError(f"{method} train failed with exit {code}")
            verify = native_verify_argv(args.python, bundle_path, args.expected_bundle_hash, run_dir)
            verify_started = time.monotonic()
            active_phase = "verify"
            code = run_child(verify, cwd=worktree, env=env, run_dir=native_root, events=events, guard=guard,
                             deadline=deadline, label=f"{method}-verify")
            phase_codes["verify"] = code
            verify_seconds = time.monotonic() - verify_started
            if code != 0:
                raise RuntimeError(f"{method} verify failed with exit {code}")
            result = _validate_run(run_dir, method, rounds, 200, args.expected_bundle_hash,
                                   bundle.get("sources", {}), pilot)
            if {name: sha256(worktree / "experiments/matched_unseen" / name) for name in SCIENCE_FILES} != science_hashes:
                raise RuntimeError("native scientific source changed during stage")
            if pilot:
                frozen_bundle = json_read(bundle_path / "bundle.json")
                eta = estimate_pilot(run_dir, {**frozen_bundle,
                    "partition": json_read(bundle_path / "partition.json"),
                    "schedule": json.loads((bundle_path / "schedule.json").read_text(encoding="utf-8")),
                    "verification_seconds": verify_seconds}, 200, result=result)
                eta_path = output / "eta.json"
                prior = json_read(eta_path) if eta_path.exists() else {
                    "bundle_hash": args.expected_bundle_hash, "source_identity": bundle.get("sources"), "methods": {}}
                if prior.get("bundle_hash") != args.expected_bundle_hash or prior.get("source_identity") != bundle.get("sources"):
                    raise ValueError("existing pilot ETA identity mismatch")
                prior["methods"][method] = {**eta, "pilot_verified": True,
                    "pilot_bundle_hash": args.expected_bundle_hash, "source_identity": bundle.get("sources"),
                    "target_rounds": 200, "pilot_reserved_peak_mib": eta["pilot_reserved_peak_mib"]}
                prior["target_rounds"] = 200
                write_json(eta_path, prior)
            recorded = record_native(args, method, batch_date, run_id, run_dir, result, bundle, start, timestamp(),
                                      evidence_root=output, exit_codes=phase_codes)
            if not recorded:
                raise RuntimeError(f"{method} scientific evidence recording failed")
            succeeded += 1
            outcomes.append({"method": method, "status": "verified", "recorded": True, "run_id": run_id,
                             "stage": args.stage, "pilot": pilot, "target_rounds": 200,
                             "completed_rounds": result.get("rounds"), "native_run": str(run_dir),
                             "phase_exit_codes": phase_codes, "exit_code": code, **recorded})
    except BaseException as exc:
        failed_method = METHODS[succeeded] if succeeded < len(METHODS) else None
        failure_state = "interrupted" if isinstance(exc, (KeyboardInterrupt, TimeoutError, ControllerSignal)) else "failed"
        outcomes.append({"method": failed_method, "status": failure_state,
                         "recorded": False, "reason": f"{type(exc).__name__}: {exc}",
                         "phase_exit_codes": locals().get("phase_codes", {}),
                         "completed_rounds": _last_observed_rounds(locals().get("run_dir", Path("/nonexistent")))})
        if failed_method:
            try:
                failure_record = record_run_state(args, failed_method, batch_date, run_id, native_root / "run", bundle, start,
                    state=failure_state, phase=locals().get("active_phase", "controller"), evidence_root=output,
                    exit_codes=locals().get("phase_codes", {}), reason=f"{type(exc).__name__}: {exc}")
                outcomes[-1]["recorded"] = bool(failure_record)
                outcomes[-1]["record_path"] = failure_record.get("record_path") if isinstance(failure_record, dict) else None
                if not failure_record:
                    outcomes[-1]["record_error"] = "failure-state record did not persist/read back"
            except Exception as record_exc:
                outcomes[-1]["recorded"] = False
                outcomes[-1]["record_error"] = f"{type(record_exc).__name__}: {record_exc}"
    finally:
        guard.stop.set()
        monitor.join(timeout=1)
    full = args.stage == "main" and succeeded == 2
    status = "verified" if full else ("pilot_pair_completed" if args.stage == "pilot" and succeeded == 2 else
             "partial" if succeeded == 1 else "failed")
    summary_value = {"stage": args.stage, "status": status,
                "requested": 2, "succeeded": succeeded, "full_paired_completion": full,
                "pilot_pair_completed": args.stage == "pilot" and succeeded == 2,
                "started_at": start, "ended_at": timestamp(), "outcomes": outcomes,
                "eta_actual_seconds": time.monotonic() - batch_started_monotonic if args.stage == "main" else None}
    write_json(output / "batch-summary.json", summary_value)
    if args.stage == "pilot" and succeeded == 2:
        eta_path = output / "eta.json"
        eta_report = json_read(eta_path)
        eta_report["batch_summary_path"] = str((output / "batch-summary.json").resolve())
        for outcome in outcomes:
            entry = eta_report["methods"][outcome["method"]]
            entry.update({"completion_path": str((Path(outcome["native_run"]) / "completion.json").resolve()),
                              "verification_path": str((Path(outcome["native_run"]) / "verification.json").resolve()),
                              "result_path": str((Path(outcome["native_run"]) / "result.json").resolve()),
                              "manifest_path": str((Path(outcome["native_run"]) / "manifest.json").resolve()),
                              "record_path": outcome["record_path"], "summary_path": outcome["summary_path"],
                              "record_sha256": outcome["record_sha256"], "summary_sha256": outcome["summary_sha256"],
                              "evidence_file_hashes": {key: sha256(Path(path)) for key, path in {
                                  "completion_path": str((Path(outcome["native_run"]) / "completion.json").resolve()),
                                  "verification_path": str((Path(outcome["native_run"]) / "verification.json").resolve()),
                                  "result_path": str((Path(outcome["native_run"]) / "result.json").resolve()),
                                  "manifest_path": str((Path(outcome["native_run"]) / "manifest.json").resolve())}.items()}})
        write_json(eta_path, eta_report)
    return 0 if full or (args.stage == "pilot" and succeeded == 2) else 2


RECORD_HEADING = "## 条件統制・完全未参加クライアント比較（別シリーズ）"
TABLE_HEADER = "| Stage | Method | Seed | Status | Record | Evidence |"
TABLE_SEPARATOR = "|---|---|---:|---|---|---|"


def _atomic_text(path: Path, content: str) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(content, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _upsert_record_row(path: Path, heading: str, run_id: str, row: str, *, record_index: bool) -> None:
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines()
    positions = [i for i, line in enumerate(lines) if line == heading]
    if len(positions) > 1:
        raise ValueError(f"duplicate record section in {path}")
    if not positions:
        block = [heading, "", TABLE_HEADER, TABLE_SEPARATOR, row]
        content = original.rstrip() + "\n\n" + "\n".join(block) + "\n"
        _atomic_text(path, content)
        return
    start = positions[0]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = lines[start:end]
    headers = [i for i, line in enumerate(section) if line == TABLE_HEADER]
    if len(headers) != 1 or headers[0] + 1 >= len(section) or section[headers[0] + 1] != TABLE_SEPARATOR:
        raise ValueError(f"record table missing or ambiguous in {path}")
    data_start = headers[0] + 2
    row_matches = [i for i in range(data_start, len(section)) if run_id in section[i] and section[i].startswith("|")]
    if len(row_matches) > 1:
        raise ValueError(f"duplicate run row in {path}: {run_id}")
    if row_matches:
        section[row_matches[0]] = row
    else:
        section.insert(data_start, row)
    lines[start:end] = section
    _atomic_text(path, "\n".join(lines).rstrip() + "\n")


def _record_paths(args: argparse.Namespace, method: str, day: str, run_id: str) -> tuple[Path, Path, Path]:
    records = Path(args.records_root)
    slug = f"cifar10-resnet18-dir01-seen16-unseen4-{'pilot3r' if args.stage == 'pilot' else '200r'}-noise0-seed0--{run_id}"
    target = records / "experiments" / method / day / slug
    return target, records / "experiments" / method / "README.md", records / "experiments/reproduction-progress.md"


def _evidence_files(run: Path, bundle_path: Path) -> dict:
    files = {}
    for path in (run / "manifest.json", run / "config.json", run / "completion.json", run / "verification.json",
                 run / "result.json", run / "metrics.jsonl", bundle_path / "bundle.json",
                 bundle_path / "config.json", bundle_path / "partition.json", bundle_path / "schedule.json"):
        if path.is_file():
            files[str(path.resolve())] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    return files


def _last_observed_rounds(run: Path) -> int | None:
    metrics_path = run / "metrics.jsonl"
    if not metrics_path.is_file():
        return None
    observed = [json.loads(line)["round"] for line in metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and "round" in json.loads(line)]
    return max(observed) if observed else None


def record_run_state(args: argparse.Namespace, method: str, day: str, run_id: str, run: Path,
                     bundle: dict, started: str, *, state: str, phase: str, evidence_root: Path,
                     result: dict | None = None, exit_codes: dict | None = None,
                     reason: str | None = None) -> dict | bool:
    """同一runの開始・終了状態を専用recordだけ更新し、readbackで確かめる。"""
    target, index, ledger = _record_paths(args, method, day, run_id)
    is_new = not target.exists()
    if is_new and state != "running":
        return False
    if not is_new and (target / "README.md").is_file() and run_id not in (target / "README.md").read_text(encoding="utf-8"):
        return False
    if not index.is_file() or not ledger.is_file():
        return False
    evidence_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(index, evidence_root / f"method-index.{state}.{uuid.uuid4().hex[:6]}.backup.md")
    shutil.copyfile(ledger, evidence_root / f"ledger.{state}.{uuid.uuid4().hex[:6]}.backup.md")
    target.mkdir(parents=True, exist_ok=True)
    ended = timestamp() if state != "running" else None
    summary = {"schema": 1, "run_id": run_id, "status": state, "method": method, "stage": args.stage,
               "seed": 0, "rounds": result.get("rounds") if result else _last_observed_rounds(run),
               "target_rounds": 200, "bundle_hash": bundle.get("bundle_hash"),
               "source_identity": bundle.get("sources"), "phase": phase, "exit_codes": exit_codes or {},
               "reason": reason, "started_at": started, "ended_at": ended,
               "metrics": result.get("metrics") if result else None,
               "per_client": result.get("per_client") if result else None,
               "phase_times": result.get("phase_times") if result else None,
               "original_sources": _evidence_files(run, Path(args.bundle))}
    write_json(target / "verified-summary.json", summary)
    readme_path = target / "README.md"
    history = ""
    if readme_path.exists():
        old = readme_path.read_text(encoding="utf-8")
        marker = "\n## 状態履歴\n"
        if marker in old:
            history = old.split(marker, 1)[1].rstrip()
    status_jp = {"running": "実行中", "verified": "成功（独立検証済み）", "failed": "失敗", "interrupted": "中断"}[state]
    body = _record_text(args, method, day, run_id, run, result, started, ended or "未終了", state=status_jp,
                        phase=phase, exit_codes=exit_codes or {}, reason=reason,
                        observed_rounds=summary["rounds"])
    history_line = f"- {timestamp()} — {state} / phase={phase} / exit={json.dumps(exit_codes or {}, sort_keys=True)}"
    history = (history + "\n" if history else "") + history_line
    _atomic_text(readme_path, body + "\n## 状態履歴\n" + history + "\n")
    def record_row(markdown: Path) -> str:
        link = Path(os.path.relpath(readme_path, markdown.parent)).as_posix()
        summary = Path(os.path.relpath(target / "verified-summary.json", markdown.parent)).as_posix()
        record_link = link if link.startswith(".") else f"./{link}"
        summary_link = summary if summary.startswith(".") else f"./{summary}"
        return f"| {args.stage} | {method} | 0 | {state} | [{run_id}]({record_link}) | [summary]({summary_link}) |"

    index_row, ledger_row = record_row(index), record_row(ledger)
    _upsert_record_row(index, RECORD_HEADING, run_id, index_row, record_index=True)
    _upsert_record_row(ledger, RECORD_HEADING, run_id, ledger_row, record_index=False)
    # 実ファイルを再読し、本文・summary・両indexのrowと相対リンクを照合する。
    reread = json_read(target / "verified-summary.json")
    if reread != summary or run_id not in readme_path.read_text(encoding="utf-8"):
        return False
    if not _contains_record_row(index, run_id, index_row) or not _contains_record_row(ledger, run_id, ledger_row):
        return False
    for markdown, row in ((index, index_row), (ledger, ledger_row)):
        persisted = next((line for line in markdown.read_text(encoding="utf-8").splitlines()
                          if line.startswith("|") and run_id in line), "")
        links = re.findall(r"\]\(([^)]+)\)", persisted)
        if len(links) != 2 or (markdown.parent / links[0]).resolve() != readme_path.resolve():
            return False
        if (markdown.parent / links[1]).resolve() != (target / "verified-summary.json").resolve():
            return False
    if state == "verified":
        native_completion = json_read(run / "completion.json")
        native_verification = json_read(run / "verification.json")
        native_result = json_read(run / "result.json")
        if native_completion.get("status") != "verified" or native_verification.get("status") != "verified":
            return False
        if native_result != result or native_verification.get("metrics") != result.get("metrics"):
            return False
        if reread.get("metrics") != native_result.get("metrics") or reread.get("per_client") != native_result.get("per_client"):
            return False
    return {"record_path": str(readme_path.resolve()), "summary_path": str((target / "verified-summary.json").resolve()),
            "index_path": str(index.resolve()), "ledger_path": str(ledger.resolve()),
            "record_sha256": sha256(readme_path), "summary_sha256": sha256(target / "verified-summary.json"),
            "index_sha256": sha256(index), "ledger_sha256": sha256(ledger),
            "native_evidence": reread["original_sources"], "status": state, "run_id": run_id}


def _contains_record_row(path: Path, run_id: str, expected: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if text.count(RECORD_HEADING) != 1:
        return False
    rows = [line for line in text.splitlines() if line.startswith("|") and run_id in line]
    return rows == [expected]


def record_native(args: argparse.Namespace, method: str, day: str, run_id: str, run: Path,
                  result: dict, bundle: dict, started: str, ended: str,
                  evidence_root: Path | None = None, exit_codes: dict | None = None) -> dict | bool:
    return record_run_state(args, method, day, run_id, run, bundle, started, state="verified", phase="verified",
                            evidence_root=evidence_root or run.parent, result=result, exit_codes=exit_codes)


def _record_text(args: argparse.Namespace, method: str, day: str, run_id: str, run: Path, result: dict | None,
                 started: str, ended: str, *, state: str, phase: str, exit_codes: dict,
                 reason: str | None, observed_rounds: int | None) -> str:
    rounds = result.get("rounds") if result else observed_rounds
    stage_description = "pilot・3 round（full nに数えない）" if args.stage == "pilot" else "paired seed 0の1試行"
    metrics = json.dumps(result.get("metrics"), ensure_ascii=False, sort_keys=True) if result and result.get("metrics") is not None else "未測定"
    per_client = json.dumps(result.get("per_client"), ensure_ascii=False, sort_keys=True) if result and result.get("per_client") is not None else "未測定"
    return f"""# {method} — 共通未参加比較 — {run_id}

## 概要と状態
- 種別: 共通runner比較
- 状態: {state}
- 目的: 同一bundle条件で学習参加16 clientと完全未参加4 clientを比較する。
- 成功条件: native completion/verificationがverified、bundle/source identity一致。
- stage: {stage_description}
- 開始日時・終了日時: {started} → {ended}
- run-id / 日付: {run_id} / {day}
- phase / exit codes: {phase} / {json.dumps(exit_codes, sort_keys=True)}
- reason: {reason or 'なし'}

## 実行環境
- 端末: 実験用PC（WSL）
- CPU・RAM・GPU・依存version: 未測定
- 実行デバイス: CUDA
- Python: {args.python}

## コードと原資料
- 手法: Fed-RoD/HPFL原著手法と共通runner実装を区別する。原著再現を主張しない。
- worktree: {args.worktree}
- native runner commit/source hash: controller evidence参照

## 条件
- CIFAR-10実データ、Dirichlet alpha 0.1、20 clients、train 0..15、完全未参加 16..19。
- seed 0、target 200 rounds、8/16参加、local epoch 1、batch 128、noise false、kappa 0。
- HPFL selectedはラベルなし128-windowの分布情報を利用する。
- 学習未参加と未知domain/classは異なる概念。

## 実行コマンドと終了状況
- 実際のargv/cwd/時刻/exit: batch events.jsonl
- 観測済みround数: {rounds if rounds is not None else '未測定'}

## 評価定義・結果と根拠
- metrics: {metrics}
- per-client n/correct/accuracy: {per_client}
- 未測定精度は未測定のまま保持。
- pilotでは未参加client精度を記録せずfull試行数に含めない。
- mainはseed0 paired n=1。SD・収束・改善達成を主張しない。

## 出力とログ
- native artifacts: {run}
- bundle hash: {args.expected_bundle_hash}
- 重み・完全ログ・raw predictionは実験用PC（WSL）のimplementation outputに保存。

## 失敗・制約・次の確認
- このrunは論文精度再現・一般的改善・資源削減を証明しない。
"""


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("pilot", "main"), required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--worktree", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--expected-bundle-hash", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--records-root", required=True)
    p.add_argument("--eta-report")
    p.add_argument("--max-wall-seconds", type=float, default=28800)
    return p


def main(argv: list[str] | None = None) -> int:
    previous = {}
    def request_stop(signum, _frame):
        raise ControllerSignal(signum)
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_stop)
        return run_batch(parser().parse_args(argv))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"controller: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except ControllerSignal as exc:
        print(f"controller: interrupted by signal {exc.signum}", file=sys.stderr)
        return 128 + exc.signum
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
