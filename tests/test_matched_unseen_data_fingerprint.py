import hashlib

import numpy as np
import pytest

from experiments.matched_unseen.data import ArrayImages, validate_dataset_fingerprints


def _fingerprint(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def _real_fixture():
    train_images = np.arange(8 * 2 * 2 * 3, dtype=np.uint8).reshape(8, 2, 2, 3)
    train_labels = np.arange(8, dtype=np.int64)
    test_images = np.arange(4 * 2 * 2 * 3, dtype=np.uint8).reshape(4, 2, 2, 3)
    test_labels = np.arange(4, dtype=np.int64)
    train_aug = ArrayImages(train_images, train_labels)
    train_eval = ArrayImages(train_images, train_labels)
    test_eval = ArrayImages(test_images, test_labels)
    hashes = {
        "train_data": _fingerprint(train_images),
        "train_labels": _fingerprint(train_labels),
        "test_data": _fingerprint(test_images),
        "test_labels": _fingerprint(test_labels),
    }
    return train_aug, train_eval, test_eval, hashes


def test_real_fingerprint_accepts_the_exact_open_dataset_arrays():
    train_aug, train_eval, test_eval, hashes = _real_fixture()
    validate_dataset_fingerprints("real", hashes, train_aug, train_eval, test_eval)
    assert train_aug.images is train_eval.images
    assert train_aug.labels is train_eval.labels


@pytest.mark.parametrize("field", ["images", "labels"])
def test_real_fingerprint_rejects_post_check_array_or_label_replacement(field):
    train_aug, train_eval, test_eval, hashes = _real_fixture()
    if field == "images":
        train_eval.images = train_eval.images.copy()
    else:
        train_eval.labels = train_eval.labels.copy()
    with pytest.raises(ValueError, match="share source|fingerprint"):
        validate_dataset_fingerprints("real", hashes, train_aug, train_eval, test_eval)


@pytest.mark.parametrize("field", ["images", "labels"])
def test_real_fingerprint_rejects_mutation_after_check(field):
    train_aug, train_eval, test_eval, hashes = _real_fixture()
    if field == "images":
        train_aug.images[0, 0, 0, 0] ^= 1
    else:
        train_aug.labels[0] += 1
    with pytest.raises(ValueError, match="fingerprint"):
        validate_dataset_fingerprints("real", hashes, train_aug, train_eval, test_eval)
