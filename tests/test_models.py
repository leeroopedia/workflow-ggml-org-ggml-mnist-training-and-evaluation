"""Tests for MNIST model architectures."""

import numpy as np
import torch

from src.models.fully_connected import MNISTFullyConnected


def test_fc_model_forward_shape():
    """Test that FC model produces correct output shape."""
    model = MNISTFullyConnected()
    x = torch.randn(32, 784)
    output = model(x)
    assert output.shape == (32, 10)


def test_fc_model_single_image():
    """Test FC model with a single image."""
    model = MNISTFullyConnected()
    x = torch.randn(1, 784)
    output = model(x)
    assert output.shape == (1, 10)


def test_fc_model_parameter_count():
    """Test that FC model has the expected number of parameters.

    FC1: 784*500 + 500 = 392,500
    FC2: 500*10 + 10 = 5,010
    Total: 397,510
    """
    model = MNISTFullyConnected()
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 784 * 500 + 500 + 500 * 10 + 10
