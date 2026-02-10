"""GGUF model export utilities.

Exports trained PyTorch and TensorFlow models to the GGUF file format
used by GGML for inference. The exported files can be loaded by the
GGML C evaluation binary (mnist-eval).

Reference: examples/mnist/mnist-train-fc.py (GGUF export section)
Reference: examples/mnist/mnist-train-cnn.py (GGUF export section)
Reference: examples/mnist/mnist-common.cpp:L417-451 (mnist_model_save)
"""

import logging
from pathlib import Path
from typing import Union

import gguf
import numpy as np

logger = logging.getLogger(__name__)


def export_fc_to_gguf(
    model: "torch.nn.Module",
    output_path: str,
) -> None:
    """Export a trained PyTorch FC model to GGUF format.

    The GGUF file contains:
    - Architecture metadata: "mnist-fc"
    - fc1.weight: [784, 500]
    - fc1.bias: [500]
    - fc2.weight: [500, 10]
    - fc2.bias: [10]

    This matches the format expected by mnist_model_init_from_file in the
    GGML C implementation.

    Args:
        model: Trained PyTorch MNISTFullyConnected model.
        output_path: Path for the output GGUF file.
    """
    import torch

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf.GGUFWriter(str(output_path), "mnist-fc")

    logger.info("Exporting FC model tensors to %s:", output_path)
    for name, param in model.state_dict().items():
        data = param.squeeze().cpu().numpy()
        logger.info("  %s\t%s", name, data.shape)
        writer.add_tensor(name, data)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    logger.info("GGUF model saved to '%s'", output_path)


def export_cnn_to_gguf(
    model: "MNISTConvolutional",
    output_path: str,
) -> None:
    """Export a trained TensorFlow CNN model to GGUF format.

    The tensor layout must be transposed to match GGML's expected format.
    TensorFlow uses NHWC layout while GGML expects specific orderings.

    The GGUF file contains:
    - Architecture metadata: "mnist-cnn"
    - conv1.kernel: [3, 3, 1, 8] (transposed from TF layout)
    - conv1.bias: [1, 1, 8]
    - conv2.kernel: [3, 3, 8, 16] (transposed from TF layout)
    - conv2.bias: [1, 1, 16]
    - dense.weight: [784, 10] (transposed)
    - dense.bias: [10]

    Reference: examples/mnist/mnist-train-cnn.py (GGUF export section)

    Args:
        model: Trained MNISTConvolutional model wrapper.
        output_path: Path for the output GGUF file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    keras_model = model.model
    writer = gguf.GGUFWriter(str(output_path), "mnist-cnn")

    # Conv1 kernel: TF shape (3,3,1,8) -> GGML expects axes [2,3] moved to [0,1]
    conv1_kernel = keras_model.layers[0].weights[0].numpy()
    conv1_kernel = np.moveaxis(conv1_kernel, [2, 3], [0, 1])
    writer.add_tensor("conv1.kernel", conv1_kernel, raw_shape=(8, 1, 3, 3))

    conv1_bias = keras_model.layers[0].weights[1].numpy()
    writer.add_tensor("conv1.bias", conv1_bias, raw_shape=(1, 8, 1, 1))

    # Conv2 kernel: TF shape (3,3,8,16) -> GGML axis reordering
    conv2_kernel = keras_model.layers[2].weights[0].numpy()
    conv2_kernel = np.moveaxis(conv2_kernel, [0, 1, 2, 3], [2, 3, 1, 0])
    writer.add_tensor("conv2.kernel", conv2_kernel, raw_shape=(16, 8, 3, 3))

    conv2_bias = keras_model.layers[2].weights[1].numpy()
    writer.add_tensor("conv2.bias", conv2_bias, raw_shape=(1, 16, 1, 1))

    # Dense weight: TF shape (784, 10) -> transposed for GGML
    dense_weight = keras_model.layers[-1].weights[0].numpy()
    dense_weight = dense_weight.transpose()
    writer.add_tensor("dense.weight", dense_weight, raw_shape=(10, 7 * 7 * 16))

    dense_bias = keras_model.layers[-1].weights[1].numpy()
    writer.add_tensor("dense.bias", dense_bias)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    logger.info("GGUF CNN model saved to '%s'", output_path)
