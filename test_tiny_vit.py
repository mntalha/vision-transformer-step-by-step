import numpy as np
import pytest

from tiny_vit import (
    CLASSES, IMAGE_SIZE, N_DET, NO_OBJECT, Example, TinyViT, backward, loss, make_dataset, match, patchify, predict,
    train, unpatchify,
)


def test_patchify_cuts_2x2_patches_left_to_right_top_to_bottom():
    image = np.arange(IMAGE_SIZE * IMAGE_SIZE, dtype=float).reshape(IMAGE_SIZE, IMAGE_SIZE)
    patches = patchify(image)

    assert patches.shape == (16, 4)
    np.testing.assert_array_equal(patches[0], [0, 1, 8, 9])         # top-left patch: ↖ ↗ ↙ ↘
    np.testing.assert_array_equal(patches[1], [2, 3, 10, 11])       # its right neighbor
    np.testing.assert_array_equal(patches[4], [16, 17, 24, 25])     # the patch below patch 0
    np.testing.assert_array_equal(unpatchify(patches), image)


def test_backward_matches_finite_differences():
    model = TinyViT()
    example = make_dataset(2, seed=3)[1]
    trace = model.forward(example.image)
    losses = loss(trace, example)
    grads = backward(model, trace, losses).weights

    def total() -> float:
        return loss(model.forward(example.image), example).total

    rng = np.random.default_rng(0)
    for name, weights in model.parameters().items():
        for index in rng.choice(weights.size, size=3, replace=False):
            position = np.unravel_index(index, weights.shape)
            saved = weights[position]
            weights[position] = saved + 1e-6
            above = total()
            weights[position] = saved - 1e-6
            below = total()
            weights[position] = saved
            assert grads[name][position] == pytest.approx((above - below) / 2e-6, rel=1e-4, abs=1e-8), name


def test_matching_pairs_each_object_with_the_cheaper_detection_row():
    model = TinyViT()
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE))
    trace = model.forward(image)
    trace.det_probabilities[:] = 0.25
    trace.boxes[:] = [[0.2, 0.2, 0.3, 0.3], [0.7, 0.7, 0.3, 0.3]]
    example = Example(image, 0, np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=int),
                      np.array([[0.7, 0.7, 0.3, 0.3], [0.2, 0.2, 0.3, 0.3]]), np.array([0, 0]))

    assert sorted(match(trace, example)) == [(0, 1), (1, 0)]       # row 0 ↔ object 1, row 1 ↔ object 0
    losses = loss(trace, example)
    assert losses.detection_box == pytest.approx(0.0)


def test_unmatched_detection_rows_learn_no_object_and_are_dropped():
    model = TinyViT()
    example = next(e for e in make_dataset(10, seed=4) if len(e.boxes) == 1)
    losses = loss(model.forward(example.image), example)

    assert list(losses.det_targets).count(NO_OBJECT) == N_DET - 1
    trace = model.forward(example.image)
    trace.det_probabilities[:] = np.eye(len(CLASSES) + 1)[[NO_OBJECT, example.label]]
    assert [d.row for d in predict(trace).detections] == [1]


def test_training_lowers_every_loss():
    model = TinyViT()
    history = train(model, make_dataset(200, seed=1), steps=150, batch_size=16)

    first, last = history[0], np.mean([list(h.values()) for h in history[-10:]], axis=0)
    for value_before, value_after in zip(first.values(), last):
        assert value_after < value_before
