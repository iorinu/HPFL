import json

import pytest
import torch

from experiments.matched_unseen.lifecycle import check_bundle, prepare_bundle


def test_synthetic_bundle_is_immutable_and_auditable(tmp_path):
    bundle = tmp_path / "bundle"
    manifest = prepare_bundle(bundle, kind="synthetic", seed=17)
    checked = check_bundle(bundle)
    assert manifest["bundle_hash"] == checked["bundle_hash"]
    assert manifest["dataset_kind"] == "synthetic"
    assert manifest["config"]["noise_on_feat"] is False
    assert manifest["config"]["noise_on_test_feat"] is False
    assert manifest["config"]["kappa"] == 0
    assert "experiments/matched_unseen/__init__.py" in manifest["sources"]["runner_files"]


def test_prepare_refuses_existing_destination(tmp_path):
    bundle = tmp_path / "bundle"
    prepare_bundle(bundle, kind="synthetic", seed=17)
    with pytest.raises(FileExistsError):
        prepare_bundle(bundle, kind="synthetic", seed=17)


def test_bundle_check_detects_modified_config(tmp_path):
    bundle = tmp_path / "bundle"
    prepare_bundle(bundle, kind="synthetic", seed=17)
    config = bundle / "config.json"
    value = json.loads(config.read_text())
    value["kappa"] = 1
    config.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="hash"):
        check_bundle(bundle)


def test_bundle_check_requires_external_trust_hash_when_supplied(tmp_path):
    bundle = tmp_path / "bundle"
    manifest = prepare_bundle(bundle, kind="synthetic", seed=17)
    with pytest.raises(ValueError, match="trusted"):
        check_bundle(bundle, "0" * 64)
    assert check_bundle(bundle, manifest["bundle_hash"])["bundle_hash"] == manifest["bundle_hash"]


def test_deadline_failure_marks_interrupted_and_publishes_no_final(tmp_path):
    from experiments.matched_unseen.training import train_run

    bundle_dir = tmp_path / "bundle"
    manifest = prepare_bundle(bundle_dir, kind="synthetic", rounds=1)
    run = tmp_path / "interrupted"
    with pytest.raises(TimeoutError):
        train_run(bundle_dir, run, method="fedrod", device="cuda" if torch.cuda.is_available() else "cpu", max_wall_seconds=1e-9,
                  expected_bundle_hash=manifest["bundle_hash"])
    assert json.loads((run / "completion.json").read_text())["status"] == "interrupted"
    assert not (run / "final-model.pt").exists()


def test_invalid_wall_limits_are_rejected_before_output(tmp_path):
    from experiments.matched_unseen.training import train_run

    for index, limit in enumerate((float("nan"), float("inf"), 0.0, -1.0)):
        output = tmp_path / f"invalid-wall-{index}"
        with pytest.raises(ValueError, match="finite and positive"):
            train_run("/not-read", output, method="fedrod", max_wall_seconds=limit)
        assert not output.exists()


def test_config_validation_rejects_nonfinite_or_unknown_values():
    from experiments.matched_unseen.bundle import CONFIG, _validate_config

    config = {**CONFIG, "dataset_kind": "synthetic", "data_root": None, "feature_dim": 512}
    invalid = {**config, "lr": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        _validate_config(invalid)
    unknown = {**config, "unreviewed_option": 1}
    with pytest.raises(ValueError, match="keys"):
        _validate_config(unknown)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="synthetic pilot checks CUDA training path")
@pytest.mark.parametrize("method", ["fedrod", "hpfl"])
def test_synthetic_pilot_never_indexes_unseen_test(monkeypatch, tmp_path, method):
    from experiments.matched_unseen import training
    from experiments.matched_unseen.bundle import prepare_bundle as create_bundle
    from experiments.matched_unseen.data import TensorImages, make_datasets as original_datasets

    bundle_dir = tmp_path / "bundle"
    bundle = create_bundle(bundle_dir, kind="synthetic", rounds=3)
    unseen_ids = set().union(*map(set, bundle["partition"]["indices"]["test"][16:]))
    train_aug, train_eval, test_eval = original_datasets("synthetic", 0, "")

    class ProtectedTest(TensorImages):
        def __init__(self, source):
            super().__init__(source.split, source.labels, source.seed, source.transform)

        def __getitem__(self, index):
            assert index not in unseen_ids, "pilot accessed unseen test sample"
            return test_eval[index]

    monkeypatch.setattr(training, "make_datasets", lambda *args: (train_aug, train_eval, ProtectedTest(test_eval)))
    run = tmp_path / "pilot"
    training.train_run(bundle_dir, run, method=method, device="cuda", pilot=True,
                       expected_bundle_hash=bundle["bundle_hash"])
    result = json.loads((run / "result.json").read_text())
    assert result["rounds"] == 3
    expected_metrics = {"shared:train"} if method == "fedrod" else {"shared:train", "selected:train"}
    assert set(result["metrics"]) == expected_metrics
    assert (run / "final-model.pt").is_file()
