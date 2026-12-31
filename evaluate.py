import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from predict import (
    BEST_MODEL_PATH,
    MNIST_MEAN,
    MNIST_STD,
    MODEL_INFO_PATH,
    MODELS_DIR,
    load_best_model,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFUSION_MATRIX_PATH = os.path.join(MODELS_DIR, "confusion_matrix.png")
SAMPLE_PREDICTIONS_PATH = os.path.join(MODELS_DIR, "sample_predictions.png")
BATCH_SIZE = 64


def load_test_loader(batch_size=BATCH_SIZE):
    """Load the MNIST testing dataset (10,000 images) with training preprocessing."""
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])

    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=test_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    return test_loader


def evaluate_model(model, test_loader):
    """Evaluate the model on all test images and compute metrics and samples."""
    model.eval()
    loss_function = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    actual_labels = []
    predicted_labels = []
    sample_images = []
    sample_actual = []
    sample_predicted = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = loss_function(outputs, labels)

            batch_size = labels.size(0)
            total_loss = total_loss + loss.item() * batch_size
            total_samples = total_samples + batch_size

            # Choose the digit index (0-9) with the highest output score.
            _, predictions = torch.max(outputs, dim=1)

            labels_list = labels.numpy().tolist()
            predictions_list = predictions.numpy().tolist()
            actual_labels.extend(labels_list)
            predicted_labels.extend(predictions_list)

            # Save the first 10 test images for visualization.
            if len(sample_images) < 10:
                for index in range(batch_size):
                    if len(sample_images) >= 10:
                        break
                    # Undo normalization so pixel values return to [0, 1] for display.
                    image_2d = images[index].squeeze(0).numpy()
                    image_unnormalized = image_2d * MNIST_STD + MNIST_MEAN
                    image_unnormalized = np.clip(image_unnormalized, 0.0, 1.0)

                    sample_images.append(image_unnormalized)
                    sample_actual.append(labels_list[index])
                    sample_predicted.append(predictions_list[index])

    average_loss = total_loss / total_samples
    accuracy = accuracy_score(actual_labels, predicted_labels)
    precision = precision_score(actual_labels, predicted_labels, average="macro")
    recall = recall_score(actual_labels, predicted_labels, average="macro")
    f1 = f1_score(actual_labels, predicted_labels, average="macro")
    matrix = confusion_matrix(actual_labels, predicted_labels)

    results = {
        "loss": average_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": matrix,
        "sample_images": sample_images,
        "sample_actual": sample_actual,
        "sample_predicted": sample_predicted,
    }
    return results


def plot_confusion_matrix(matrix, save_path):
    """Draw and save a 10 x 10 confusion matrix using Matplotlib."""
    figure, axis = plt.subplots(figsize=(8, 7))
    color_map = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(color_map, ax=axis)

    digits = list(range(10))
    axis.set_xticks(digits)
    axis.set_yticks(digits)
    axis.set_xlabel("Predicted Digit")
    axis.set_ylabel("Actual Digit")
    axis.set_title("MNIST Confusion Matrix (Best Model)")

    # Write the exact count inside each square of the confusion matrix.
    max_value = matrix.max()
    threshold = max_value / 2.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            cell_value = matrix[row, col]
            if cell_value > threshold:
                text_color = "white"
            else:
                text_color = "black"
            axis.text(
                col,
                row,
                str(cell_value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    figure.tight_layout()
    figure.savefig(save_path, dpi=150)
    return figure


def plot_sample_predictions(images, actual_labels, predicted_labels, save_path):
    """Display 10 test images with their actual and predicted labels."""
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    flat_axes = axes.flatten()

    for index in range(len(images)):
        axis = flat_axes[index]
        actual = actual_labels[index]
        predicted = predicted_labels[index]

        axis.imshow(images[index], cmap="gray")
        if actual == predicted:
            title_color = "green"
        else:
            title_color = "red"

        axis.set_title(
            f"Actual: {actual} | Pred: {predicted}",
            color=title_color,
            fontsize=10,
        )
        axis.axis("off")

    figure.suptitle("Sample MNIST Test Predictions", fontsize=14)
    figure.tight_layout()
    figure.savefig(save_path, dpi=150)
    return figure


def main():
    """Run full evaluation of the best model and save visualizations."""
    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(MODEL_INFO_PATH):
        print("Error: Saved best model not found. Run 'python train.py' first.")
        sys.exit(1)

    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading best model and MNIST test dataset...")
    model, model_info = load_best_model()
    test_loader = load_test_loader()

    print(f"Evaluating: {model_info['experiment_name']}")
    print(
        f"Architecture: 784 -> {model_info['hidden_size_1']} -> "
        f"{model_info['hidden_size_2']} -> 10"
    )
    print(
        f"Training Config: lr={model_info['learning_rate']}, "
        f"epochs={model_info['epochs']}, batch_size={model_info['batch_size']}"
    )

    results = evaluate_model(model, test_loader)

    print("\n===== Best Model Evaluation Metrics =====")
    print(f"Test Loss:      {results['loss']:.4f}")
    print(f"Test Accuracy:  {results['accuracy'] * 100:.2f}% ({results['accuracy']:.4f})")
    print(f"Precision:      {results['precision']:.4f} (macro)")
    print(f"Recall:         {results['recall']:.4f} (macro)")
    print(f"F1-Score:       {results['f1_score']:.4f} (macro)")

    print("\n===== Confusion Matrix (rows = actual, columns = predicted) =====")
    print(results["confusion_matrix"])

    plot_confusion_matrix(results["confusion_matrix"], CONFUSION_MATRIX_PATH)
    plot_sample_predictions(
        results["sample_images"],
        results["sample_actual"],
        results["sample_predicted"],
        SAMPLE_PREDICTIONS_PATH,
    )

    print(f"\nSaved confusion matrix image to: {CONFUSION_MATRIX_PATH}")
    print(f"Saved sample predictions image to: {SAMPLE_PREDICTIONS_PATH}")

    # Open plot windows when running with an interactive display backend.
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
