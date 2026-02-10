"""Training loop for the fully connected MNIST model using PyTorch.

Implements the training procedure matching the GGML C implementation's
native training path, using PyTorch as the training framework and
exporting weights to GGUF format for GGML evaluation.

Reference: examples/mnist/mnist-train-fc.py
Reference: examples/mnist/mnist-common.cpp:L412-415 (mnist_model_train)
"""

import logging
from time import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from torch.autograd import Variable

from src.models.fully_connected import MNISTFullyConnected

logger = logging.getLogger(__name__)

# Training defaults matching the GGML C implementation
DEFAULT_BATCH_SIZE = 1000   # MNIST_NBATCH_LOGICAL
DEFAULT_NUM_EPOCHS = 30
DEFAULT_LEARNING_RATE = 1e-3  # AdamW default alpha


def train_fully_connected(
    data_dir: str = "data",
    num_epochs: int = DEFAULT_NUM_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: Optional[str] = None,
) -> Tuple[MNISTFullyConnected, Dict[str, float]]:
    """Train the fully connected MNIST model.

    Args:
        data_dir: Root directory for MNIST data download.
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate for Adam optimizer.
        device: Device to train on ("cpu", "cuda"). Auto-detected if None.

    Returns:
        Tuple of (trained model, metrics dict with test_loss and test_accuracy).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Training FC model on %s for %d epochs", device, num_epochs)

    # Load data
    train_data = dsets.MNIST(
        root=data_dir, train=True,
        transform=transforms.ToTensor(), download=True,
    )
    test_data = dsets.MNIST(
        root=data_dir, train=False,
        transform=transforms.ToTensor(),
    )

    loader_kwargs = dict(batch_size=batch_size, num_workers=4, pin_memory=True)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_data, shuffle=True, **loader_kwargs,
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=test_data, shuffle=False, **loader_kwargs,
    )

    # Initialize model
    model = MNISTFullyConnected()
    if device == "cuda":
        model.cuda()

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    t_start = time()
    for epoch in range(num_epochs):
        model.train()
        loss_history = []
        ncorrect = 0

        for i, (images, labels) in enumerate(train_loader):
            images = Variable(images.view(-1, 28 * 28))
            labels = Variable(labels)

            if device == "cuda":
                images = images.cuda()
                labels = labels.cuda()

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            loss_history.append(loss.cpu().data.item())
            _, predictions = torch.max(outputs, 1)
            ncorrect += (predictions == labels).sum().item()

            loss.backward()
            optimizer.step()

            if (i + 1) * batch_size % 10000 == 0:
                loss_mean = np.mean(loss_history)
                accuracy = ncorrect / ((i + 1) * batch_size)
                logger.info(
                    "Epoch [%02d/%d], Step [%05d/%d], Loss: %.4f, Accuracy: %.2f%%",
                    epoch + 1, num_epochs,
                    (i + 1) * batch_size, len(train_data),
                    loss_mean, 100 * accuracy,
                )

    training_time = time() - t_start
    logger.info("Training completed in %.2f seconds", training_time)

    # Evaluation
    model.eval()
    metrics = _evaluate(model, test_loader, loss_fn, device)
    logger.info(
        "Test loss: %.6f +/- %.6f, Test accuracy: %.2f%% +/- %.2f%%",
        metrics["test_loss"], metrics["test_loss_unc"],
        100 * metrics["test_accuracy"], 100 * metrics["test_accuracy_unc"],
    )

    return model, metrics


def _evaluate(
    model: MNISTFullyConnected,
    test_loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    device: str,
) -> Dict[str, float]:
    """Evaluate the model on the test set.

    Args:
        model: Trained model.
        test_loader: Test data loader.
        loss_fn: Loss function.
        device: Device string.

    Returns:
        Dictionary with test_loss, test_loss_unc, test_accuracy, test_accuracy_unc.
    """
    loss_history = []
    ncorrect = 0
    ntotal = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.view(-1, 28 * 28)
            labels = labels

            if device == "cuda":
                images = images.cuda()
                labels = labels.cuda()

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            loss_history.append(loss.cpu().item())
            _, predictions = torch.max(outputs, 1)
            ncorrect += (predictions == labels).sum().cpu().item()
            ntotal += labels.size(0)

    loss_mean = float(np.mean(loss_history))
    loss_unc = float(np.std(loss_history) / np.sqrt(max(len(loss_history) - 1, 1)))
    accuracy = ncorrect / ntotal
    accuracy_unc = float(np.sqrt(accuracy * (1.0 - accuracy) / ntotal))

    return {
        "test_loss": loss_mean,
        "test_loss_unc": loss_unc,
        "test_accuracy": accuracy,
        "test_accuracy_unc": accuracy_unc,
    }
