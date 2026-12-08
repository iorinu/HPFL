import json
import subprocess
import sys


def _run(*args):
    return subprocess.run([sys.executable, "-m", "experiments.matched_unseen.cli", *args],
                          text=True, capture_output=True)


def test_cli_prepare_and_check_synthetic_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    prepared = _run("prepare", "--kind", "synthetic", "--output", str(bundle), "--rounds", "2")
    assert prepared.returncode == 0, prepared.stderr
    bundle_hash = json.loads(prepared.stdout)["bundle_hash"]
    checked = _run("check", "--bundle", str(bundle), "--bundle-hash", bundle_hash)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["dataset_kind"] == "synthetic"


def test_cli_rejects_unknown_arguments():
    result = _run("check", "--bundle", "/no/such/bundle", "--bundle-hash", "0" * 64, "--mistyped-option")
    assert result.returncode != 0
    assert "unrecognized arguments" in result.stderr
