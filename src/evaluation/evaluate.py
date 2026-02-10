"""Evaluation of trained MNIST models from GGUF files.

Loads a trained model from GGUF format and evaluates it on the MNIST test
dataset, computing accuracy and loss metrics. This mirrors the functionality
of the GGML C evaluation binary (mnist-eval).

Reference: examples/mnist/mnist-eval.cpp
Reference: examples/mnist/mnist-common.cpp:L385-410 (mnist_model_eval)
"""

import logging
from pathlib import Path
from time import time
from typing import Dict, Optional

import gguf
import numpy as np

from src.data.dataset import MNISTDataLoader, MNIST_NCLASSES, MNIST_NINPUT

logger = logging.getLogger(__name__)


def evaluate_gguf_model(
    model_path: str,
    data_dir: str = "data/MNIST/raw",
    print_sample: bool = True,
) -> Dict[str, float]:
    """Evaluate a GGUF model on the MNIST test set.

    Loads model weights from a GGUF file, reconstructs the forward computation
    graph, and runs inference on all test images. Reports loss, accuracy, and
    optionally displays a sample prediction.

    This mirrors the C implementation in mnist-eval.cpp which:
    1. Loads model via mnist_model_init_from_file
    2. Builds computation graph via mnist_model_build
    3. Evaluates via mnist_model_eval
    4. Reports loss and accuracy via ggml_opt_result_loss/accuracy

    Args:
        model_path: Path to the GGUF model file.
        data_dir: Directory containing MNIST test data in IDX format.
        print_sample: Whether to print a random sample prediction.

    Returns:
        Dictionary with test_loss, test_accuracy, and per-sample predictions.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    logger.info("Loading model from %s", model_path)
    t_start = time()

    # Load GGUF file
    reader = gguf.GGUFReader(str(model_path))

    # Determine architecture from metadata
    arch = _get_architecture(reader)
    logger.info("Model architecture: %s", arch)

    # Load weights
    weights = _load_weights(reader)

    t_load = time() - t_start
    logger.info("Loaded model in %.2f ms", t_load * 1000)

    # Load test data
    loader = MNISTDataLoader(data_dir)
    images, labels = loader.load_test_data()

    # Run inference
    t_eval_start = time()
    if arch == "mnist-fc":
        predictions, logits = _eval_fc(weights, images)
    elif arch == "mnist-cnn":
        predictions, logits = _eval_cnn(weights, images)
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    t_eval = time() - t_eval_start

    # Compute metrics
    true_labels = np.argmax(labels, axis=1)
    accuracy = np.mean(predictions == true_labels)
    accuracy_unc = np.sqrt(accuracy * (1.0 - accuracy) / len(true_labels))

    # Cross-entropy loss
    logits_softmax = _softmax(logits)
    eps = 1e-7
    loss_per_sample = -np.sum(labels * np.log(logits_softmax + eps), axis=1)
    loss = float(np.mean(loss_per_sample))
    loss_unc = float(np.std(loss_per_sample) / np.sqrt(len(loss_per_sample) - 1))

    logger.info(
        "Evaluated %d images in %.2f ms (%.2f us/image)",
        len(images), t_eval * 1000, t_eval * 1e6 / len(images),
    )
    logger.info("Test loss: %.6f +/- %.6f", loss, loss_unc)
    logger.info("Test accuracy: %.2f%% +/- %.2f%%", 100 * accuracy, 100 * accuracy_unc)

    if print_sample:
        idx = np.random.randint(len(images))
        sample_str = loader.print_image(images, idx)
        print(sample_str)
        print(f"Predicted digit: {predictions[idx]}, True label: {true_labels[idx]}")

    return {
        "test_loss": loss,
        "test_loss_unc": loss_unc,
        "test_accuracy": float(accuracy),
        "test_accuracy_unc": float(accuracy_unc),
        "predictions": predictions.tolist(),
    }


def _get_architecture(reader: gguf.GGUFReader) -> str:
    """Extract architecture name from GGUF metadata."""
    for field in reader.fields.values():
        if field.name == "general.architecture":
            return str(bytes(field.parts[-1]), encoding="utf-8")
    raise ValueError("GGUF file missing 'general.architecture' metadata")


def _load_weights(reader: gguf.GGUFReader) -> Dict[str, np.ndarray]:
    """Load all tensor weights from a GGUF file."""
    weights = {}
    for tensor in reader.tensors:
        weights[tensor.name] = tensor.data.copy()
    return weights


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


def _eval_fc(
    weights: Dict[str, np.ndarray],
    images: np.ndarray,
) -> tuple:
    """Run fully connected model inference.

    Forward pass: logits = fc2_weight @ relu(fc1_weight @ images + fc1_bias) + fc2_bias

    Args:
        weights: Dictionary of weight tensors loaded from GGUF.
        images: Input images of shape (N, 784).

    Returns:
        Tuple of (predictions array, logits array).
    """
    fc1_weight = weights["fc1.weight"]
    fc1_bias = weights["fc1.bias"]
    fc2_weight = weights["fc2.weight"]
    fc2_bias = weights["fc2.bias"]

    # FC1 + ReLU
    hidden = images @ fc1_weight.T + fc1_bias
    hidden = np.maximum(hidden, 0)  # ReLU

    # FC2
    logits = hidden @ fc2_weight.T + fc2_bias

    predictions = np.argmax(logits, axis=1)
    return predictions, logits


def _eval_cnn(
    weights: Dict[str, np.ndarray],
    images: np.ndarray,
) -> tuple:
    """Run CNN model inference using numpy convolutions.

    This is a simplified numpy implementation of the CNN forward pass.
    For production use, prefer the GGML C binary or framework-native evaluation.

    Args:
        weights: Dictionary of weight tensors loaded from GGUF.
        images: Input images of shape (N, 784).

    Returns:
        Tuple of (predictions array, logits array).
    """
    batch_size = images.shape[0]
    # Reshape to (N, 1, 28, 28) for convolution
    x = images.reshape(batch_size, 1, 28, 28)

    # Conv1: (1, 8, 3, 3) with same padding + ReLU
    conv1_kernel = weights["conv1.kernel"]
    conv1_bias = weights["conv1.bias"].reshape(1, -1, 1, 1)
    x = _conv2d_same(x, conv1_kernel, conv1_bias)
    x = np.maximum(x, 0)  # ReLU

    # MaxPool 2x2
    x = _maxpool2d(x, 2)

    # Conv2: (8, 16, 3, 3) with same padding + ReLU
    conv2_kernel = weights["conv2.kernel"]
    conv2_bias = weights["conv2.bias"].reshape(1, -1, 1, 1)
    x = _conv2d_same(x, conv2_kernel, conv2_bias)
    x = np.maximum(x, 0)  # ReLU

    # MaxPool 2x2
    x = _maxpool2d(x, 2)

    # Flatten and dense
    x = x.reshape(batch_size, -1)
    dense_weight = weights["dense.weight"]
    dense_bias = weights["dense.bias"]
    logits = x @ dense_weight.T + dense_bias

    predictions = np.argmax(logits, axis=1)
    return predictions, logits


def _conv2d_same(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """Simple 2D convolution with 'same' padding using numpy.

    Args:
        x: Input of shape (N, C_in, H, W).
        kernel: Kernel of shape (C_out, C_in, kH, kW).
        bias: Bias of shape (1, C_out, 1, 1).

    Returns:
        Output of shape (N, C_out, H, W).
    """
    n, c_in, h, w = x.shape
    c_out, _, kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    x_padded = np.pad(x, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)))
    out = np.zeros((n, c_out, h, w), dtype=np.float32)

    for co in range(c_out):
        for ci in range(c_in):
            for krow in range(kh):
                for kcol in range(kw):
                    out[:, co] += (
                        kernel[co, ci, krow, kcol]
                        * x_padded[:, ci, krow:krow + h, kcol:kcol + w]
                    )

    return out + bias


def _maxpool2d(x: np.ndarray, pool_size: int) -> np.ndarray:
    """2D max pooling.

    Args:
        x: Input of shape (N, C, H, W).
        pool_size: Pooling window size (square).

    Returns:
        Output of shape (N, C, H // pool_size, W // pool_size).
    """
    n, c, h, w = x.shape
    oh = h // pool_size
    ow = w // pool_size
    out = np.zeros((n, c, oh, ow), dtype=np.float32)

    for i in range(oh):
        for j in range(ow):
            window = x[
                :, :,
                i * pool_size:(i + 1) * pool_size,
                j * pool_size:(j + 1) * pool_size,
            ]
            out[:, :, i, j] = window.max(axis=(2, 3))

    return out
