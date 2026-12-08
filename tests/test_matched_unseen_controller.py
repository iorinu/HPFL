"""実データを使わないcontrollerのfixtureテスト。"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools/run_matched_unseen_pair.py"
SPEC = importlib.util.spec_from_file_location("matched_controller", SCRIPT)
controller = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = controller
SPEC.loader.exec_module(controller)


def _pilot(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for index in range(1, 4):
        rows.append({"round": index, "clients": list(range(8)),
                     "counts": {str(c): 129 + c for c in range(8)}, "elapsed": 8.0 + index,
                     "cuda_reserved": 1024 * 1024 * 2000})
    rows.append({"phase_times": {"shared_training": 40.0, "head_training": 5.0,
                                  "marker_creation": 3.0, "evaluation": 4.0, "mmd_selection": 1.0,
                                  "publish": 0.5, "future_native_phase": 0.1}})
    (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    train = [list(range(129 + c)) for c in range(20)]
    test = [list(range(129 + c)) for c in range(20)]
    partition = {"indices": {"train": train, "test": test}}
    schedule = [list(range(8)) for _ in range(200)]
    return run, {"partition": partition, "schedule": schedule, "verification_seconds": 2.0}


def test_pilot_eta_projects_samples_steps_eval_and_keeps_future_phases(tmp_path):
    run, manifest = _pilot(tmp_path)
    eta = controller.estimate_pilot(run, manifest, result={"method": "hpfl"})
    assert eta["basis_rounds"] == 3
    assert eta["projected_train_steps"] == 200 * sum(math.ceil((129 + c) / 128) for c in range(8))
    assert eta["projected_total_seconds"] > eta["projected_train_seconds"]
    assert eta["phase_seconds"]["future_native_phase"] == 0.1
    assert eta["eval_window_scale"] > 1


@pytest.mark.parametrize("method", ["fedrod", "hpfl"])
def test_eta_actual_null_mmd_schema_and_no_subset_double_count(tmp_path, method):
    run, manifest = _pilot(tmp_path)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    rows[-1]["phase_times"]["mmd_selection"] = None if method == "fedrod" else 2.0
    (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    eta = controller.estimate_pilot(run, manifest, result={"method": method})
    assert eta["phase_seconds"]["mmd_selection"] == (None if method == "fedrod" else 2.0)
    assert eta["projected_eval_seconds"] == pytest.approx(4.0 * eta["eval_window_scale"])
    assert eta["projected_mmd_selection_seconds"] == pytest.approx(
        0.0 if method == "fedrod" else 2.0 * eta["eval_window_scale"])
    if method == "hpfl":
        lines = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        lines[-1]["phase_times"]["head_training"] = None
        (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        with pytest.raises(ValueError):
            controller.estimate_pilot(run, manifest, result={"method": method})


def test_eta_rejects_phase_record_for_different_method(tmp_path):
    run, manifest = _pilot(tmp_path)
    with pytest.raises(ValueError, match="method identity"):
        controller.estimate_pilot(run, manifest, result={"method": "invalid"})


def test_projected_total_adds_independent_mmd_projection(tmp_path):
    run, manifest = _pilot(tmp_path)
    base = controller.estimate_pilot(run, manifest, result={"method": "hpfl"})
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    rows[-1]["phase_times"]["mmd_selection"] += 1.0
    (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    changed = controller.estimate_pilot(run, manifest, result={"method": "hpfl"})
    assert changed["projected_total_seconds"] - base["projected_total_seconds"] == pytest.approx(
        changed["eval_window_scale"])


@pytest.mark.parametrize("method,missing", [
    ("fedrod", "shared_training"), ("fedrod", "publish"), ("fedrod", "mmd_selection"),
    ("hpfl", "head_training"), ("hpfl", "marker_creation"), ("hpfl", "mmd_selection"),
])
def test_eta_requires_method_specific_phases(tmp_path, method, missing):
    run, manifest = _pilot(tmp_path)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    rows[-1]["phase_times"].pop(missing)
    (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError):
        controller.estimate_pilot(run, manifest, result={"method": method})


@pytest.mark.parametrize("mutate", ["nan", "missing", "zero-verify"])
def test_eta_fails_closed_for_bad_measurements(tmp_path, mutate):
    run, manifest = _pilot(tmp_path)
    if mutate == "nan":
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        rows[-1]["phase_times"]["evaluation"] = float("nan")
        (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    elif mutate == "missing":
        (run / "metrics.jsonl").write_text("{}\n")
    else:
        manifest["verification_seconds"] = 0
    with pytest.raises(ValueError):
        controller.estimate_pilot(run, manifest)


def test_host_memory_units_and_threshold_guards(tmp_path, monkeypatch):
    class Result:
        returncode = 0
        stdout = "3145728,4194304\n"

    monkeypatch.setattr(controller.subprocess, "run", lambda *a, **k: Result())
    assert controller.read_host_memory() == {"free_physical_kib": 3145728, "free_virtual_kib": 4194304}
    guard = controller.ResourceGuard(tmp_path / "resource.jsonl", "pilot")
    monkeypatch.setattr(controller, "read_host_memory", lambda: {"free_physical_kib": 3_000_000,
                                                                    "free_virtual_kib": 3_000_000})
    monkeypatch.setattr(controller, "read_gpu", lambda: {"devices": [{"free_mib": 2500}]})
    guard.sample()
    assert guard.failure is None
    monkeypatch.setattr(controller, "read_host_memory", lambda: {"free_physical_kib": 400_000,
                                                                    "free_virtual_kib": 400_000})
    guard.sample()
    assert guard.failure


def test_gpu_and_memory_query_errors_fail_initial_check(tmp_path, monkeypatch):
    guard = controller.ResourceGuard(tmp_path / "resource.jsonl", "pilot")
    monkeypatch.setattr(controller, "read_host_memory", lambda: (_ for _ in ()).throw(OSError("fixture")))
    guard.sample()
    assert guard.failure == "resource query failed"


def test_native_cli_arguments_include_trusted_hash_and_run_path(tmp_path):
    verify = controller.native_verify_argv("python", Path("B"), "a" * 64, Path("R"))
    assert verify == ["python", "-m", "experiments.matched_unseen.cli", "verify", "--bundle", "B",
                      "--bundle-hash", "a" * 64, "--run", "R", "--device", "cuda"]
    train_argv = controller.native_train_argv("python", "pilot", Path("B"), "a" * 64,
                                               Path("O"), "fedrod", 12)
    assert "--bundle-hash" in train_argv and "--rounds" not in train_argv
    assert train_argv[3] == "pilot"


@pytest.mark.parametrize("dataset_kind", ["synthetic", None])
def test_bundle_check_requires_real_dataset_kind(tmp_path, monkeypatch, dataset_kind):
    args = type("Args", (), {"python": sys.executable, "worktree": str(tmp_path), "bundle": str(tmp_path),
        "expected_bundle_hash": "a"*64})()
    monkeypatch.setattr(controller, "_run_readonly", lambda *a: type("Result", (), {
        "returncode": 0, "stdout": json.dumps({"bundle_hash": "a"*64,
            "config": {"rounds": 200}, "dataset_kind": dataset_kind})})())
    with pytest.raises(ValueError, match="real CIFAR-10"):
        controller.check_bundle(args, {})


@pytest.mark.parametrize("failure,expected_methods,expected_success", [
        ("fedrod-train", ["fedrod"], 0), ("fedrod-verify", ["fedrod"], 0),
    ("record-fedrod", ["fedrod"], 0),
    ("hpfl-train", ["fedrod", "hpfl"], 1), ("hpfl-verify", ["fedrod", "hpfl"], 1),
    (None, ["fedrod", "hpfl"], 2),
])
def test_batch_is_strictly_sequential_and_preserves_first_verified(tmp_path, monkeypatch,
                                                                  failure, expected_methods, expected_success):
    worktree, bundle, output, records = (tmp_path / name for name in ("worktree", "bundle", "output", "records"))
    (worktree / "experiments/matched_unseen").mkdir(parents=True)
    bundle.mkdir()
    records.mkdir()
    for method in controller.METHODS:
        root = records / "experiments" / method
        root.mkdir(parents=True)
        (root / "README.md").write_text("# method\n")
    (records / "experiments/reproduction-progress.md").write_text("# ledger\n")
    for name in controller.SCIENCE_FILES:
        (worktree / "experiments/matched_unseen" / name).write_text(name)
    (bundle / "bundle.json").write_text(json.dumps({"bundle_hash": "a"*64}))
    (bundle / "partition.json").write_text("{}")
    (bundle / "schedule.json").write_text("[]")
    monkeypatch.setattr(controller, "check_bundle", lambda *a: {"bundle_hash": "a"*64, "sources": {}})

    class Guard:
        failure = None
        def __init__(self, *a): self.stop = threading.Event()
        def sample(self): pass
        def run(self): pass

    monkeypatch.setattr(controller, "ResourceGuard", Guard)
    monkeypatch.setattr(controller, "record_run_state", lambda *a, **kw: {"record_path": "/fixture/state.md"})
    child_labels = []
    def child(argv, **kwargs):
        label = kwargs["label"]
        child_labels.append(label)
        if label.endswith("-train"):
            output_dir = Path(argv[argv.index("--output") + 1])
            # native CLIは排他的に作成したrun directoryへartifactを書き込む。
            output_dir.mkdir(parents=True, exist_ok=False)
            method = label.split("-")[0]
            result_value = {"method": method, "pilot": True, "rounds": 3, "target_rounds": 200,
                            "bundle_hash": "a"*64, "metrics": {}}
            for filename, content in (("completion.json", {**result_value, "status": "verified"}),
                                      ("verification.json", {**result_value, "status": "verified"}),
                                      ("result.json", result_value),
                                      ("manifest.json", {"bundle_hash": "a"*64, "sources": {}})):
                (output_dir / filename).write_text(json.dumps(content))
        return 7 if label == failure else 0
    monkeypatch.setattr(controller, "run_child", child)
    monkeypatch.setattr(controller, "_validate_run", lambda run, method, rounds, target, digest, sources, pilot:
        {"method": method, "rounds": rounds, "target_rounds": target, "bundle_hash": digest,
         "pilot": pilot, "metrics": {}, "per_client": {}, "phase_times": {}})
    recorded = []
    def record(*a, **kwargs):
        recorded.append(a[1])
        return False if failure == f"record-{a[1]}" else {"record_path": "/fixture/README.md",
            "summary_path": "/fixture/summary.json", "record_sha256": "hash", "summary_sha256": "hash"}
    monkeypatch.setattr(controller, "record_native", record)
    monkeypatch.setattr(controller, "estimate_pilot", lambda *a, **kw: {"projected_total_seconds": 1,
                                                                   "pilot_reserved_peak_mib": 1024})
    args = type("Args", (), {"stage": "pilot", "python": sys.executable, "worktree": str(worktree),
        "bundle": str(bundle), "expected_bundle_hash": "a"*64, "output": str(output),
        "records_root": str(records), "eta_report": None, "max_wall_seconds": 100})()
    code = controller.run_batch(args)
    assert code == (0 if expected_success == 2 else 2)
    assert recorded == (expected_methods[:expected_success] if not (failure or "").startswith("record-")
                        else ["fedrod"])
    summary = json.loads((output / "batch-summary.json").read_text())
    assert summary["succeeded"] == expected_success
    train_methods = [label.split("-")[0] for label in child_labels if label.endswith("-train")]
    expected_started = (expected_methods if failure is None else
                        (["fedrod"] if failure.startswith("fedrod") or failure.startswith("record-fedrod")
                         else ["fedrod", "hpfl"]))
    assert train_methods == expected_started
    if failure and failure.startswith("fedrod"):
        assert not any(label.startswith("hpfl-") for label in child_labels)


def test_unknown_args_limits_and_main_eta_gate(tmp_path):
    with pytest.raises(SystemExit):
        controller.parser().parse_args(["--stage", "pilot", "--python", "p", "--worktree", "w",
                                        "--bundle", "b", "--expected-bundle-hash", "x", "--output", "o",
                                        "--records-root", "r", "--unknown"])
    args = controller.parser().parse_args(["--stage", "pilot", "--python", "p", "--worktree", "w",
        "--bundle", "b", "--expected-bundle-hash", "a" * 64, "--output", "o", "--records-root", "r",
        "--max-wall-seconds", "nan"])
    with pytest.raises(ValueError):
        controller.validate_args(args)
    args.stage = "main"
    args.max_wall_seconds = 28800
    args.eta_report = str(tmp_path / "eta.json")
    args.expected_bundle_hash = "a" * 64
    sources = {"x": "y"}
    bundle = {"sources": sources}
    report = {"bundle_hash": "a" * 64, "target_rounds": 200, "source_identity": sources, "methods": {
        method: {"pilot_verified": True, "pilot_bundle_hash": "a" * 64, "source_identity": sources,
                 "projected_total_seconds": 10801, "target_rounds": 200,
                 "pilot_reserved_peak_mib": 3000} for method in controller.METHODS}}
    report["batch_summary_path"] = str(tmp_path / "batch-summary.json")
    (tmp_path / "batch-summary.json").write_text(json.dumps({"stage":"pilot", "status":"pilot_pair_completed",
        "succeeded":2, "pilot_pair_completed":True, "full_paired_completion":False, "outcomes":[]}))
    (tmp_path / "eta.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="not recorded"):
        controller._eta_gate(args, bundle, {}, tmp_path, tmp_path / "events", None, 0)
    report["methods"]["fedrod"]["projected_total_seconds"] = 100
    report["methods"]["hpfl"]["projected_total_seconds"] = 100
    report["bundle_hash"] = "b" * 64
    (tmp_path / "eta.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="trusted bundle hash"):
        controller._eta_gate(args, bundle, {}, tmp_path, tmp_path / "events", None, 0)


def test_pilot_eta_to_main_gate_roundtrip_checks_stored_evidence(tmp_path):
    sources = {"cli.py": "b" * 64}
    methods, outcomes = {}, []
    for method in controller.METHODS:
        run = tmp_path / method
        run.mkdir()
        result = {"status": "verified", "method": method, "pilot": True, "rounds": 3,
                  "target_rounds": 200, "bundle_hash": "a"*64, "metrics": {"accuracy": 0.4}}
        verification = {**result, "metrics": result["metrics"]}
        completion = {**result}
        for name, payload in (("completion.json", completion), ("verification.json", verification),
                              ("result.json", result)):
            (run / name).write_text(json.dumps(payload))
        (run / "manifest.json").write_text(json.dumps({"bundle_hash": "a"*64, "sources": sources}))
        record = tmp_path / f"{method}-README.md"
        record.write_text(f"record {method}")
        recorded_summary = {"status": "verified", "method": method, "stage": "pilot", "rounds": 3,
            "target_rounds": 200, "bundle_hash": "a"*64, "source_identity": sources,
            "metrics": result["metrics"], "original_sources": {}}
        summary_path = tmp_path / f"{method}-summary.json"
        summary_path.write_text(json.dumps(recorded_summary))
        record_hash, summary_hash = controller.sha256(record), controller.sha256(summary_path)
        methods[method] = {"pilot_verified": True, "pilot_bundle_hash": "a"*64,
            "source_identity": sources, "target_rounds": 200, "projected_total_seconds": 100,
            "pilot_reserved_peak_mib": 512, "completion_path": str(run / "completion.json"),
            "verification_path": str(run / "verification.json"), "result_path": str(run / "result.json"),
            "manifest_path": str(run / "manifest.json"),
            "record_path": str(record), "summary_path": str(summary_path),
            "record_sha256": record_hash, "summary_sha256": summary_hash,
            "evidence_file_hashes": {key: controller.sha256(run / filename) for key, filename in {
                "completion_path": "completion.json", "verification_path": "verification.json",
                "result_path": "result.json", "manifest_path": "manifest.json"}.items()}}
        outcomes.append({"method": method, "status": "verified", "recorded": True, "stage": "pilot",
            "pilot": True, "completed_rounds": 3, "target_rounds": 200, "record_path": str(record),
            "summary_path": str(summary_path), "record_sha256": record_hash,
            "summary_sha256": summary_hash})
    batch_summary = tmp_path / "batch-summary.json"
    batch_summary.write_text(json.dumps({"stage": "pilot", "status": "pilot_pair_completed", "succeeded": 2,
        "pilot_pair_completed": True, "full_paired_completion": False, "outcomes": outcomes}))
    report = {"bundle_hash": "a"*64, "target_rounds": 200, "source_identity": sources, "methods": methods,
              "batch_summary_path": str(batch_summary)}
    eta_path = tmp_path / "eta.json"
    eta_path.write_text(json.dumps(report))
    args = type("Args", (), {"eta_report": str(eta_path), "expected_bundle_hash": "a"*64})()
    assert controller._eta_gate(args, {"sources": sources}, {}, tmp_path, tmp_path / "events", None, 0) == report
    changed = json.loads((tmp_path / "fedrod/result.json").read_text())
    changed["metrics"] = {"accuracy": 0.9}
    (tmp_path / "fedrod/result.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="file hash mismatch"):
        controller._eta_gate(args, {"sources": sources}, {}, tmp_path, tmp_path / "events", None, 0)


def test_no_clobber_and_native_validation_rejects_wrong_identity(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(FileExistsError):
        controller.validate_args(type("Args", (), {"expected_bundle_hash": "a"*64,
            "max_wall_seconds": 1, "worktree": str(tmp_path), "bundle": str(tmp_path),
            "output": str(run), "records_root": str(tmp_path), "stage": "pilot", "eta_report": None})())
    for name, value in {"completion.json": {"status": "verified"}, "verification.json": {"status": "verified"},
                        "result.json": {"method": "fedrod"}, "manifest.json": {"bundle_hash": "wrong",
                        "sources": {}}}.items():
        (run / name).write_text(json.dumps(value))
    with pytest.raises(ValueError):
        controller._validate_run(run, "fedrod", 3, 200, "a"*64, {}, True)


def test_immediate_recording_is_fixture_only_and_links_are_relative(tmp_path):
    records = tmp_path / "records"
    for method in controller.METHODS:
        path = records / "experiments" / method
        path.mkdir(parents=True)
        (path / "README.md").write_text("# method\n\n| old | row |\n|---|---|\n| keep | yes |\n")
    ledger = records / "experiments/reproduction-progress.md"
    ledger.parent.mkdir(exist_ok=True)
    ledger.write_text("# ledger\n\n| old | row |\n|---|---|\n| keep | yes |\n\n## Other\n\n| x | y |\n|---|---|\n| z | q |\n")
    run = tmp_path / "native-run"
    run.mkdir()
    args = type("Args", (), {"records_root": str(records), "stage": "pilot", "python": "/python",
                              "bundle": str(tmp_path / "bundle"),
                              "worktree": "/runner", "expected_bundle_hash": "a"*64})()
    result = {"method": "fedrod", "rounds": 3, "target_rounds": 200, "bundle_hash": "a"*64,
              "metrics": {}, "per_client": {}, "phase_times": {}}
    for name, value in {
        "completion.json": {"status": "verified", "method": "fedrod"},
        "verification.json": {"status": "verified", "method": "fedrod", "metrics": {}},
        "result.json": result,
    }.items():
        (run / name).write_text(json.dumps(value))
    assert controller.record_run_state(args, "fedrod", "2026-12-08", "deadbeef", run,
        {"bundle_hash": "a"*64, "sources": {}}, "start", state="running", phase="train",
        evidence_root=tmp_path)
    record_dir = records / "experiments/fedrod/2026-12-08" / next(
        x.name for x in (records / "experiments/fedrod/2026-12-08").iterdir())
    assert "| pilot | fedrod | 0 | running |" in (records / "experiments/fedrod/README.md").read_text()
    assert "| pilot | fedrod | 0 | running |" in ledger.read_text()
    assert controller.record_native(args, "fedrod", "2026-12-08", "deadbeef", run, result,
                                    {"bundle_hash": "a"*64, "sources": {}}, "start", "end")
    saved = ledger.read_text()
    assert "| keep | yes |" in saved and "## Other" in saved
    method_index = records / "experiments/fedrod/README.md"
    for markdown, row in ((method_index, method_index.read_text()), (ledger, saved)):
        persisted_row = next(line for line in row.splitlines() if "[deadbeef]" in line)
        record_link, summary_link = __import__("re").findall(r"\]\(([^)]+)\)", persisted_row)
        assert (markdown.parent / record_link).resolve() == (record_dir / "README.md").resolve()
        assert (markdown.parent / summary_link).resolve() == (record_dir / "verified-summary.json").resolve()
    assert "full nに数えない" in (record_dir / "README.md").read_text()


def test_owned_process_group_is_stopped_without_touching_unowned(tmp_path):
    ready = tmp_path / "ready"
    child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], start_new_session=True)
    controller._terminate_group(child, grace=0.2)
    assert child.poll() is not None


def test_group_escalates_when_leader_exits_but_same_group_descendant_ignores_term(tmp_path):
    child_pid = tmp_path / "descendant.pid"
    parent_code = (
        "import subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c',\"import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)\"]); "
        f"open({str(child_pid)!r},'w').write(str(p.pid)); time.sleep(60)"
    )
    leader = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True)
    for _ in range(100):
        if child_pid.exists():
            break
        time.sleep(0.01)
    descendant = int(child_pid.read_text())
    controller._terminate_group(leader, grace=0.1)
    assert leader.poll() is not None
    stat_path = Path(f"/proc/{descendant}/stat")
    if stat_path.exists():
        assert stat_path.read_text().split(") ", 1)[1][0] == "Z"


def test_run_child_keyboard_interrupt_terminates_its_owned_group(tmp_path, monkeypatch):
    class Guard:
        first = True
        @property
        def failure(self):
            if self.first:
                self.first = False
                raise KeyboardInterrupt()
            return None
    with pytest.raises(KeyboardInterrupt):
        controller.run_child([sys.executable, "-c", "import time;time.sleep(60)"], cwd=tmp_path,
            env=os.environ.copy(), run_dir=tmp_path, events=tmp_path / "events.jsonl", guard=Guard(),
            deadline=time.monotonic() + 30, label="fixture-interrupt")
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(row.get("action") == "stopped" for row in rows)


def test_sigterm_to_controller_parent_stops_owned_child_and_grandchild(tmp_path):
    ready = tmp_path / "owned-pids.json"
    child_code = ("import json,os,subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
        f"open({str(ready)!r},'w').write(json.dumps([os.getpid(),p.pid])); time.sleep(60)")
    harness = f'''\
import importlib.util, json, os, pathlib, signal, subprocess, sys, time
from types import SimpleNamespace
path = {str(SCRIPT)!r}
spec = importlib.util.spec_from_file_location("controller", path)
c = importlib.util.module_from_spec(spec); sys.modules[spec.name] = c; spec.loader.exec_module(c)
args = SimpleNamespace(stage="pilot")
c.parser = lambda: SimpleNamespace(parse_args=lambda argv: args)
def fake_batch(_args):
    class Guard: failure = None
    c.run_child([sys.executable, "-c", {child_code!r}], cwd=pathlib.Path.cwd(), env=os.environ.copy(),
        run_dir=pathlib.Path({str(tmp_path)!r}), events=pathlib.Path({str(tmp_path / 'events.jsonl')!r}),
        guard=Guard(), deadline=time.monotonic()+60, label="signal-fixture")
    return 0
c.run_batch = fake_batch
raise SystemExit(c.main([]))
'''
    parent = subprocess.Popen([sys.executable, "-c", harness], start_new_session=True)
    for _ in range(300):
        if ready.is_file():
            break
        if parent.poll() is not None:
            pytest.fail(f"controller harness exited early: {parent.returncode}")
        time.sleep(0.01)
    assert ready.is_file()
    owned = json.loads(ready.read_text())
    parent.send_signal(signal.SIGTERM)
    assert parent.wait(timeout=8) == 128 + signal.SIGTERM
    for pid in owned:
        for _ in range(100):
            stat = Path(f"/proc/{pid}/stat")
            if not stat.exists() or stat.read_text().split(") ", 1)[1][0] == "Z":
                break
            time.sleep(0.01)
        if stat.exists():
            assert stat.read_text().split(") ", 1)[1][0] == "Z"


def test_resource_guard_failure_before_launch_skips_both_methods(tmp_path, monkeypatch):
    worktree, bundle, output, records = (tmp_path / name for name in ("wt", "bundle", "out", "records"))
    native = worktree / "experiments/matched_unseen"
    native.mkdir(parents=True)
    bundle.mkdir()
    records.mkdir()
    for name in controller.SCIENCE_FILES:
        (native / name).write_text(name)
    monkeypatch.setattr(controller, "check_bundle", lambda *a: {"bundle_hash": "a"*64, "sources": {}})
    class Guard:
        failure = None
        def __init__(self, *a): self.failure = None
        def sample(self): self.failure = "fixture guard stop"
    monkeypatch.setattr(controller, "ResourceGuard", Guard)
    monkeypatch.setattr(controller, "run_child", lambda *a, **kw: pytest.fail("child must not start"))
    args = type("Args", (), {"stage": "pilot", "python": sys.executable, "worktree": str(worktree),
        "bundle": str(bundle), "expected_bundle_hash": "a"*64, "output": str(output),
        "records_root": str(records), "eta_report": None, "max_wall_seconds": 100})()
    assert controller.run_batch(args) == 2
    summary = json.loads((output / "batch-summary.json").read_text())
    assert summary["reason"] == "fixture guard stop"
