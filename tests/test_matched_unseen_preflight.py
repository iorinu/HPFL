import torch
from torch import nn
from torch.utils.data import Dataset

from experiments.matched_unseen.training import (
    build_markers,
    initialize_fedrod_personal_heads,
    train_hpfl_heads,
)
from experiments.matched_unseen.core import require_finite
from experiments.matched_unseen.core import prediction_fingerprint, require_prediction_fingerprint
from experiments.matched_unseen.verification import validate_artifact_tensors, validate_window_records
from experiments.matched_unseen.bundle import _model


class _ReadCountingDataset(Dataset):
    def __init__(self, values, transform_name):
        self.values = values
        self.transform_name = transform_name
        self.reads = []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        self.reads.append(index)
        return self.values[index], index % 10


class _SmallFeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(3)
        self.linear = nn.Linear(3, 10)

    def forward(self, value):
        features = self.bn(value)
        return self.linear(features), features


def test_fedrod_p_heads_match_normal_initialization_and_restore_rng():
    torch.manual_seed(914)
    expected_next = torch.rand(8)
    torch.manual_seed(914)
    heads = initialize_fedrod_personal_heads(seed=2, device="cpu")
    actual_next = torch.rand(8)
    assert torch.equal(actual_next, expected_next)
    assert set(heads) == set(range(16))
    assert abs(float(heads[0].weight.std()) - 0.01) < 0.0003
    assert torch.count_nonzero(heads[0].bias) == 0
    assert not torch.equal(heads[0].weight, heads[1].weight)


def test_hpfl_head_uses_augmentation_and_markers_use_eval_transform_without_shared_updates():
    values = [torch.tensor([float(i), 1.0, -1.0]) for i in range(32)]
    augmented = _ReadCountingDataset(values, "train_aug")
    evaluation = _ReadCountingDataset(values, "train_eval")
    train_ids = [[client, client + 16] for client in range(16)]
    model = _SmallFeatureModel()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}

    heads = train_hpfl_heads(model, augmented, train_ids, seed=5, device="cpu")
    markers = build_markers(model, evaluation, train_ids, device="cpu")

    assert set(heads) == set(range(16))
    assert len(augmented.reads) == 32
    assert len(evaluation.reads) == 32
    assert all(marker.shape == (2, 3) for marker in markers.values())
    assert all(torch.equal(before[key], model.state_dict()[key]) for key in before)
    assert not model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    assert any(not torch.equal(heads[0].weight, model.linear.weight) for _ in [0])


def test_nonfinite_guard_rejects_nan_and_inf():
    for invalid in (float("nan"), float("inf"), -float("inf")):
        try:
            require_finite(torch.tensor([invalid]), "test tensor")
        except FloatingPointError:
            continue
        raise AssertionError("non-finite tensor was accepted")


def test_window_validator_rejects_missing_scores_nan_and_gaps():
    good = [{"client": 0, "start": 0, "count": 2, "selected_head": 0,
             "scores": [float(i) for i in range(16)]}]
    validate_window_records(good, {0: 2}, candidates=16)
    short = [{**good[0], "scores": [1.0] * 15}]
    invalid = [{**good[0], "scores": [float("nan")] + [1.0] * 15}]
    gap = [{**good[0], "start": 1}]
    for rows in (short, invalid, gap):
        try:
            validate_window_records(rows, {0: 2}, candidates=16)
        except (ValueError, FloatingPointError):
            continue
        raise AssertionError("invalid window metadata was accepted")


def test_window_validator_covers_128_and_final_remainder_exactly():
    windows = [
        {"client": 0, "start": 0, "count": 128, "selected_head": 0, "scores": [0.0] * 16},
        {"client": 0, "start": 128, "count": 2, "selected_head": 1, "scores": [0.0] * 16},
    ]
    assert validate_window_records(windows, {0: 130}, candidates=16) == 130


def test_saved_hpfl_state_rejects_marker_shape_and_nan():
    model = _model()
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    classifier = {key: value.detach().clone() for key, value in model.linear.state_dict().items()}
    artifact = {
        "method": "hpfl", "shared": state, "personal": {},
        "heads": {client: classifier for client in range(16)},
        "markers": {client: torch.zeros((2, 512)) for client in range(16)},
    }
    bundle = {"partition": {"indices": {"train": [[0, 1] for _ in range(16)]}}}
    validate_artifact_tensors(artifact, bundle, model=model)
    artifact["markers"][4] = torch.zeros((1, 512))
    try:
        validate_artifact_tensors(artifact, bundle, model=model)
    except ValueError:
        pass
    else:
        raise AssertionError("marker count mismatch was accepted")
    artifact["markers"][4] = torch.zeros((2, 512))
    artifact["markers"][4][0, 0] = float("nan")
    try:
        validate_artifact_tensors(artifact, bundle, model=model)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("non-finite saved marker was accepted")


def test_prediction_fingerprint_changes_when_one_sample_prediction_changes():
    original = {"shared:0": [1, 2, 3], "selected:0": [3, 2, 1]}
    changed = {"shared:0": [1, 2, 4], "selected:0": [3, 2, 1]}
    assert prediction_fingerprint(original) != prediction_fingerprint(changed)
    try:
        require_prediction_fingerprint(changed, prediction_fingerprint(original))
    except ValueError:
        pass
    else:
        raise AssertionError("modified sample predictions passed fingerprint verification")
