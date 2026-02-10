#!/usr/bin/env python3
"""Train an MNIST model and export to GGUF format.

Supports two architectures:
  - mnist-fc:  Fully connected network (PyTorch, 2 linear layers)
  - mnist-cnn: Convolutional network (TensorFlow/Keras, 2 conv + dense)

Usage:
    # Train FC model with defaults (30 epochs, batch size 1000)
    python scripts/train.py --arch mnist-fc --output models/mnist-fc-f32.gguf

    # Train CNN model
    python scripts/train.py --arch mnist-cnn --output models/mnist-cnn-f32.gguf

    # Custom training parameters
    python scripts/train.py --arch mnist-fc --epochs 50 --batch-size 500 --lr 0.0005

    # Show all options
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=["mnist-fc", "mnist-cnn"],
        help="Model architecture: 'mnist-fc' (fully connected) or 'mnist-cnn' (convolutional)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for the GGUF model file (default: models/<arch>-f32.gguf)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root directory for MNIST data (default: data)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs (default: 30)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Training batch size (default: 1000)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Validation split fraction for CNN training (default: 0.1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for FC training: 'cpu' or 'cuda' (auto-detected if omitted)",
    )

    args = parser.parse_args()

    if args.output is None:
        args.output = f"models/{args.arch}-f32.gguf"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting MNIST training workflow")
    logger.info("Architecture: %s", args.arch)
    logger.info("Output: %s", args.output)

    if args.arch == "mnist-fc":
        _train_fc(args)
    elif args.arch == "mnist-cnn":
        _train_cnn(args)

    logger.info("Training complete. Model saved to %s", args.output)


def _train_fc(args: argparse.Namespace) -> None:
    """Train fully connected model with PyTorch and export to GGUF."""
    from src.training.train_fc import train_fully_connected
    from src.utils.gguf_export import export_fc_to_gguf

    model, metrics = train_fully_connected(
        data_dir=args.data_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
    )

    export_fc_to_gguf(model, args.output)

    logger.info("Final metrics - Loss: %.6f, Accuracy: %.2f%%",
                metrics["test_loss"], 100 * metrics["test_accuracy"])


def _train_cnn(args: argparse.Namespace) -> None:
    """Train CNN model with TensorFlow and export to GGUF."""
    from src.training.train_cnn import train_convolutional
    from src.utils.gguf_export import export_cnn_to_gguf

    model, metrics = train_convolutional(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.val_split,
    )

    export_cnn_to_gguf(model, args.output)

    logger.info("Final metrics - Loss: %.6f, Accuracy: %.2f%%",
                metrics["test_loss"], 100 * metrics["test_accuracy"])


if __name__ == "__main__":
    main()
