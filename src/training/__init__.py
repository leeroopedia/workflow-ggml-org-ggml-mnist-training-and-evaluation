"""Training loops for MNIST models."""

from src.training.train_fc import train_fully_connected
from src.training.train_cnn import train_convolutional

__all__ = [
    "train_fully_connected",
    "train_convolutional",
]
