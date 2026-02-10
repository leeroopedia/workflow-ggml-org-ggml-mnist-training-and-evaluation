"""Training loop for the convolutional MNIST model using TensorFlow.

Implements the CNN training procedure matching the GGML C implementation,
using TensorFlow/Keras as the training framework and exporting weights
to GGUF format for GGML evaluation.

Reference: examples/mnist/mnist-train-cnn.py
"""

import logging
from time import time
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.models.convolutional import MNISTConvolutional

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 1000
DEFAULT_NUM_EPOCHS = 30
DEFAULT_VALIDATION_SPLIT = 0.1
MNIST_NCLASSES = 10


def train_convolutional(
    num_epochs: int = DEFAULT_NUM_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_split: float = DEFAULT_VALIDATION_SPLIT,
) -> Tuple[MNISTConvolutional, Dict[str, float]]:
    """Train the convolutional MNIST model using TensorFlow/Keras.

    Args:
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        validation_split: Fraction of training data to use for validation.

    Returns:
        Tuple of (trained model wrapper, metrics dict with test_loss and test_accuracy).
    """
    logger.info("Training CNN model for %d epochs", num_epochs)

    # Load data
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize to [0, 1] and add channel dimension
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    logger.info("Training samples: %d, Test samples: %d", len(x_train), len(x_test))

    # One-hot encode labels
    y_train = keras.utils.to_categorical(y_train, MNIST_NCLASSES)
    y_test = keras.utils.to_categorical(y_test, MNIST_NCLASSES)

    # Build and compile model
    cnn = MNISTConvolutional()
    cnn.compile()
    cnn.summary()

    # Train
    t_start = time()
    cnn.model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=num_epochs,
        validation_split=validation_split,
    )
    logger.info("Training completed in %.2f seconds", time() - t_start)

    # Evaluate
    score = cnn.model.evaluate(x_test, y_test, verbose=0)
    metrics = {
        "test_loss": float(score[0]),
        "test_accuracy": float(score[1]),
    }
    logger.info(
        "Test loss: %.6f, Test accuracy: %.2f%%",
        metrics["test_loss"], 100 * metrics["test_accuracy"],
    )

    return cnn, metrics
