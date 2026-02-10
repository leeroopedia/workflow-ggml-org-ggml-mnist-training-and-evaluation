# GGML MNIST Training and Evaluation

> Train and evaluate MNIST handwritten digit classifiers using GGML's native optimization framework, with support for both fully connected and convolutional architectures.

## Overview

### What is this?

A complete machine learning workflow for training neural networks to recognize handwritten digits (0-9) from the MNIST dataset. It demonstrates the full lifecycle — from data loading through training to evaluation — using the [GGML](https://github.com/ggml-org/ggml) tensor computation library's optimization APIs. Models are saved in the GGUF format, the standard model format used across the GGML ecosystem.

### Why use this?

GGML is a C/C++ tensor library designed for efficient inference on consumer hardware. This workflow serves as the canonical reference for using GGML's training capabilities (`ggml-opt` API), showing how to:

- Build trainable computation graphs with automatic differentiation
- Use the AdamW optimizer with gradient accumulation
- Leverage hardware-accelerated backends (CPU, CUDA, Metal) for both training and inference
- Export models to GGUF format for portable deployment

Without this workflow, you'd need to piece together the training pipeline from low-level GGML API calls and manually handle data loading, batch processing, and optimizer state management.

### When to use this?

- You want to understand GGML's native training capabilities through a concrete example
- You need a reference implementation for the `ggml-opt` optimization API
- You want to train a simple model and export it to GGUF format for GGML inference
- You need to evaluate a GGUF model's accuracy on standardized benchmark data

**Example use cases:**
- Learning how GGML's automatic differentiation and optimization work
- Benchmarking GGML training performance across different hardware backends
- Building and testing GGUF model export pipelines from PyTorch or TensorFlow
- Verifying that externally-trained models produce correct results when loaded into GGML

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (for fully connected model training)
- TensorFlow 2.13+ (for CNN model training — optional if only using FC)
- `gguf` Python package (for model export/import)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-ggml-mnist-training-and-evaluation.git
cd workflow-ggml-org-ggml-mnist-training-and-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Download MNIST data
python scripts/download_data.py

# 2. Train a fully connected model (30 epochs, ~97% accuracy)
python scripts/train.py --arch mnist-fc --output models/mnist-fc-f32.gguf

# 3. Evaluate the trained model on the test set
python scripts/evaluate.py --model models/mnist-fc-f32.gguf
```

---

## Project Structure

```
workflow-ggml-org-ggml-mnist-training-and-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and constants
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # MNIST data loading and download
│   │   └── idx_parser.py         # IDX binary format parser
│   ├── models/
│   │   ├── __init__.py
│   │   ├── fully_connected.py    # FC model (PyTorch): 784 -> 500 -> 10
│   │   └── convolutional.py      # CNN model (TensorFlow): conv -> pool -> dense
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_fc.py           # FC training loop (PyTorch)
│   │   └── train_cnn.py          # CNN training loop (TensorFlow)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluate.py           # GGUF model evaluation with numpy inference
│   └── utils/
│       ├── __init__.py
│       └── gguf_export.py        # GGUF model export for FC and CNN
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── evaluate.py               # Main evaluation entry point
│   └── download_data.py          # MNIST data download utility
└── tests/
    ├── __init__.py
    ├── test_idx_parser.py        # IDX format parser tests
    └── test_models.py            # Model architecture tests
```

**Why this structure?** The repository follows standard ML project conventions, separating data handling, model definitions, training logic, and evaluation into distinct modules. This mirrors the separation of concerns in the GGML C implementation (where `mnist-common.cpp` contains the core logic, while `mnist-train.cpp` and `mnist-eval.cpp` are entry points). The `scripts/` directory provides clear CLI entry points, and `config/` documents all tunable parameters in one place.

---

## Configuration

Default hyperparameters are defined in `config/default.yaml` and match the constants from the GGML C implementation (`examples/mnist/mnist-common.h`).

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--arch` | Model architecture (`mnist-fc` or `mnist-cnn`) | Required |
| `--epochs` | Number of training epochs | `30` |
| `--batch-size` | Logical batch size (gradient accumulation boundary) | `1000` |
| `--lr` | Learning rate for AdamW optimizer | `0.001` |
| `--val-split` | Validation split fraction (CNN only) | `0.1` |
| `--device` | Compute device: `cpu` or `cuda` (FC only, auto-detected) | Auto |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps matching the GGML C implementation:

#### Step 1: Obtain Training Data

```bash
python scripts/download_data.py --data-dir data/MNIST/raw
```

Downloads the MNIST dataset (60,000 training + 10,000 test images) in IDX binary format. Images are 28x28 grayscale pixels; labels are integers 0-9.

#### Step 2-5: Train the Model

**Fully Connected Model (PyTorch):**
```bash
python scripts/train.py --arch mnist-fc --output models/mnist-fc-f32.gguf \
    --epochs 30 --batch-size 1000 --lr 0.001
```

Architecture: `Input(784) -> Linear(500) -> ReLU -> Linear(10)`

**Convolutional Model (TensorFlow):**
```bash
python scripts/train.py --arch mnist-cnn --output models/mnist-cnn-f32.gguf \
    --epochs 30 --batch-size 1000 --val-split 0.1
```

Architecture: `Conv2D(8,3x3) -> Pool(2x2) -> Conv2D(16,3x3) -> Pool(2x2) -> Dense(10)`

Both commands handle model initialization, computation graph construction, training with AdamW optimizer, and GGUF export in one step.

#### Step 6: Evaluate the Model

```bash
python scripts/evaluate.py --model models/mnist-fc-f32.gguf --data-dir data/MNIST/raw
```

Loads the GGUF model, runs inference on all 10,000 test images, and reports:
- Cross-entropy loss with uncertainty
- Classification accuracy with uncertainty
- A sample digit prediction with ASCII art visualization

### Expected Results

| Architecture | Test Accuracy | Test Loss |
|-------------|---------------|-----------|
| mnist-fc | ~97.5% | ~0.08 |
| mnist-cnn | ~99.0% | ~0.03 |

### Advanced Options

**Custom training device:**
```bash
python scripts/train.py --arch mnist-fc --device cuda --output models/mnist-fc-f32.gguf
```

**Using GGUF models with the GGML C binaries:**

The exported GGUF files are fully compatible with GGML's native C evaluation binary:
```bash
# Build GGML from source (see https://github.com/ggml-org/ggml)
# Then evaluate with the C binary:
./build/bin/mnist-eval models/mnist-fc-f32.gguf data/MNIST/raw/t10k-images-idx3-ubyte data/MNIST/raw/t10k-labels-idx1-ubyte
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The Python code follows PEP 8 conventions with type hints on function signatures. Source references to the GGML C implementation are included as comments throughout the codebase.

---

## Architecture Details

### Training Paths

This workflow supports two training approaches:

1. **Python Training (this repository):** Train models using PyTorch (FC) or TensorFlow (CNN), then export weights to GGUF format. This is the recommended path for experimentation.

2. **Native GGML Training (C/C++):** The GGML C implementation in the [source repository](https://github.com/ggml-org/ggml/tree/master/examples/mnist) trains directly using the `ggml-opt` API with automatic differentiation. Both paths produce identical GGUF files.

### GGUF Format

GGUF (GGML Universal File Format) stores model weights with metadata:
- `general.architecture`: Architecture identifier (`mnist-fc` or `mnist-cnn`)
- Tensor data: Named weight tensors with shape and type information

### Key GGML APIs Referenced

| API | Purpose | Source |
|-----|---------|--------|
| `ggml_opt_dataset_init` | Initialize dataset for batch iteration | `src/ggml-opt.cpp` |
| `mnist_model_init_random` | Create model with random weights | `examples/mnist/mnist-common.cpp` |
| `mnist_model_build` | Build forward computation graph | `examples/mnist/mnist-common.cpp` |
| `ggml_opt_fit` | High-level training loop | `src/ggml-opt.cpp` |
| `ggml_opt_epoch` | Single epoch training/evaluation | `src/ggml-opt.cpp` |
| `ggml_opt_result_accuracy` | Extract accuracy metrics | `src/ggml-opt.cpp` |

---

## References

- [GGML Repository](https://github.com/ggml-org/ggml) — The GGML tensor computation library
- [GGML MNIST Example](https://github.com/ggml-org/ggml/tree/master/examples/mnist) — Original C/C++ implementation
- [GGML Optimization API](https://github.com/ggml-org/ggml/blob/master/include/ggml-opt.h) — `ggml-opt` header documentation
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/) — Original dataset by Yann LeCun

---

## License

This project is provided as a reference implementation. See the [GGML repository](https://github.com/ggml-org/ggml) for the original license terms (MIT).
