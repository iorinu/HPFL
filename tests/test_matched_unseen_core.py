import pytest
import torch

from experiments.matched_unseen.core import (
    aggregate_states,
    StreamingStateAccumulator,
    largest_remainder,
    make_schedule,
    score_windows,
    summarize,
    load_fedrod_losses,
)


def test_largest_remainder_is_stable_and_conserves_count():
    result = largest_remainder([0.5, 0.5, 0.0], 5)
    assert result == [3, 2, 0]
    assert sum(result) == 5


def test_schedule_is_fixed_unique_and_train_only():
    schedule = make_schedule(seed=0, rounds=5)
    assert len(schedule) == 5
    assert all(len(row) == 8 and len(set(row)) == 8 for row in schedule)
    assert all(0 <= client < 16 for row in schedule for client in row)
    assert schedule == make_schedule(seed=0, rounds=5)


def test_aggregate_averages_float_and_maxes_integer_buffers():
    result = aggregate_states([
        ({"weight": torch.tensor([1.]), "tracked": torch.tensor(2)}, 1),
        ({"weight": torch.tensor([5.]), "tracked": torch.tensor(7)}, 3),
    ])
    assert torch.equal(result["weight"], torch.tensor([4.]))
    assert torch.equal(result["tracked"], torch.tensor(7))


def test_streaming_accumulator_uses_device_and_releases_each_input():
    acc = StreamingStateAccumulator(device="cpu")
    acc.add({"weight": torch.tensor([1.]), "tracked": torch.tensor(2)}, 1)
    acc.add({"weight": torch.tensor([5.]), "tracked": torch.tensor(7)}, 3)
    result = acc.result()
    assert result["weight"].device.type == "cpu"
    assert torch.equal(result["weight"], torch.tensor([4.]))
    assert torch.equal(result["tracked"], torch.tensor(7))


def test_window_scoring_uses_all_markers_and_does_not_accept_labels():
    markers = [torch.tensor([[0.0], [0.1]]), torch.tensor([[4.0], [4.1]])]
    features = torch.tensor([[0.02], [0.08], [0.04]])
    selected, scores = score_windows(features, markers)
    assert selected == 0
    assert len(scores) == 2
    assert scores[0] < scores[1]


def test_summary_reports_client_macro_and_sample_micro():
    result = summarize({0: (8, 10), 1: (0, 2)})
    assert result["macro_accuracy"] == pytest.approx(0.4)
    assert result["micro_accuracy"] == pytest.approx(8 / 12)


def test_fedrod_personal_loss_has_no_gradient_to_g_or_features():
    losses = load_fedrod_losses(
        "/home/iori/src/github.com/iorinu/fedrod-kernel7-1kkq9o7x/src/fedrod/losses.py"
    )
    logits = torch.randn(4, 3, requires_grad=True)
    features = torch.randn(4, 5, requires_grad=True)
    head = torch.nn.Linear(5, 3)
    targets = torch.tensor([0, 1, 2, 1])
    losses.personal_loss(logits, features, head, targets).backward()
    assert logits.grad is None
    assert features.grad is None
    assert head.weight.grad is not None


def test_fedrod_brm_shared_gradient_is_unchanged_by_detached_erm():
    losses = load_fedrod_losses(
        "/home/iori/src/github.com/iorinu/fedrod-kernel7-1kkq9o7x/src/fedrod/losses.py"
    )
    logits_base = torch.randn(5, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 1, 0])
    counts = torch.tensor([4, 3, 2])
    losses.balanced_softmax_loss(logits_base, targets, counts).backward()
    expected_gradient = logits_base.grad.clone()

    logits = logits_base.detach().clone().requires_grad_(True)
    features = torch.randn(5, 4, requires_grad=True)
    head = torch.nn.Linear(4, 3)
    brm = losses.balanced_softmax_loss(logits, targets, counts)
    erm = losses.personal_loss(logits, features, head, targets)
    (brm + erm).backward()
    assert torch.allclose(logits.grad, expected_gradient)
    assert features.grad is None
    assert head.weight.grad is not None
