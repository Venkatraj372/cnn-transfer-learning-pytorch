"""Run: pytest -q"""
import copy

import numpy as np
import torch
import torch.nn as nn

from models import MLP, SmallCNN, accuracy, fit, n_params, sample_per_class


def test_output_shapes_and_feature_map_size():
    x = torch.zeros(4, 1, 28, 28)
    assert SmallCNN(10)(x).shape == (4, 10)
    assert MLP(10)(x).shape == (4, 10)
    assert SmallCNN(10).features(x).shape == (4, 64, 7, 7)   # two 2×2 pools: 28 -> 14 -> 7


def test_conv_layers_share_weights():
    # a 3×3 conv with 32 filters has 32*(9+1) params no matter how big the image is
    conv = SmallCNN().features[0]
    assert sum(p.numel() for p in conv.parameters()) == 32 * (3 * 3 * 1 + 1)


def test_cnn_has_fewer_weights_per_layer_than_a_dense_equivalent():
    # first conv: 320 params; a dense layer mapping 784 pixels to 32×28×28 outputs would need ~19.7M
    assert n_params(SmallCNN().features[0]) < 784 * 32 * 28 * 28 / 1000


def test_sample_per_class_is_balanced_and_reproducible():
    y = np.repeat(np.arange(5), 100)
    a, b = sample_per_class(y, 7, seed=3), sample_per_class(y, 7, seed=3)
    assert np.array_equal(a, b)
    assert np.all(np.bincount(y[a]) == 7)


def test_frozen_features_do_not_change_during_training():
    torch.manual_seed(0)
    model = SmallCNN(5)
    before = copy.deepcopy(model.features.state_dict())
    for p in model.features.parameters():
        p.requires_grad = False
    X, y = torch.rand(64, 1, 28, 28), torch.randint(0, 5, (64,))
    fit(model, X, y, epochs=2, params=[p for p in model.parameters() if p.requires_grad])
    for k, v in model.features.state_dict().items():
        if "running" not in k and "num_batches" not in k:      # batch-norm running stats aside
            assert torch.equal(v, before[k]), k


def test_cnn_learns_a_simple_visual_rule():
    # class = whether the bright bar is horizontal or vertical, anywhere in the image
    torch.manual_seed(0)
    X = torch.zeros(400, 1, 28, 28)
    y = torch.randint(0, 2, (400,))
    pos = torch.randint(4, 24, (400,))
    for i in range(400):
        if y[i] == 0:
            X[i, 0, pos[i], 4:24] = 1.0
        else:
            X[i, 0, 4:24, pos[i]] = 1.0
    model = SmallCNN(2)
    fit(model, X[:300], y[:300], epochs=5, batch_size=32)
    assert accuracy(model, X[300:], y[300:]) > 0.95
