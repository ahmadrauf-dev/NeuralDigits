import json
import os
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DigitClassifier

# Project paths (relative to this file so scripts work from any directory).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
MODEL_INFO_PATH = os.path.join(MODELS_DIR, "best_model_info.json")

# MLflow configuration (SQLite enables both experiment tracking and Model Registry).
MLFLOW_DB_PATH = os.path.join(BASE_DIR, "mlflow.db")
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH}"
MLFLOW_ARTIFACTS_DIR = os.path.join(BASE_DIR, "mlruns")
MLFLOW_EXPERIMENT_NAME = "Handwritten_Digit_Recognition"
REGISTERED_MODEL_NAME = "Handwritten_Digit_Recognition_Best_Model"

# Shared dataset and reproducibility settings.
BATCH_SIZE = 64
RANDOM_SEED = 42
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# Six manual hyperparameter tuning experiments (including 1 with data augmentation).
EXPERIMENTS = [
    {
        "name": "Experiment_1_LR0.01_E5_128_64",
        "learning_rate": 0.01,
        "epochs": 5,
        "hidden_size_1": 128,
        "hidden_size_2": 64,
        "use_augmentation": False,
    },
    {
        "name": "Experiment_2_LR0.001_E5_128_64",
        "learning_rate": 0.001,
        "epochs": 5,
        "hidden_size_1": 128,
        "hidden_size_2": 64,
        "use_augmentation": False,
    },
    {
        "name": "Experiment_3_LR0.001_E10_128_64",
        "learning_rate": 0.001,
        "epochs": 10,
        "hidden_size_1": 128,
        "hidden_size_2": 64,
        "use_augmentation": False,
    },
    {
        "name": "Experiment_4_LR0.0005_E10_128_64",
        "learning_rate": 0.0005,
        "epochs": 10,
        "hidden_size_1": 128,
        "hidden_size_2": 64,
        "use_augmentation": False,
    },
    {
        "name": "Experiment_5_LR0.001_E10_256_128",
        "learning_rate": 0.001,
        "epochs": 10,
        "hidden_size_1": 256,
        "hidden_size_2": 128,
        "use_augmentation": False,
    },
    {
        "name": "Experiment_6_Aug_LR0.001_E15_256_128",
        "learning_rate": 0.001,
        "epochs": 15,
        "hidden_size_1": 256,
        "hidden_size_2": 128,
        "use_augmentation": True,
    },
]


def load_mnist_data(batch_size=BATCH_SIZE, use_augmentation=False):
    """Download, preprocess, and wrap MNIST train and test sets in DataLoaders."""
    test_transform = transforms.Compose([
        # Step 1: Convert each PIL image (0 to 255) into a PyTorch tensor (0.0 to 1.0).
        # Neural networks require numeric tensors, and scaling keeps numbers small.
        transforms.ToTensor(),
        # Step 2: Normalize using MNIST mean (0.1307) and standard deviation (0.3081).
        # Centering values around 0 makes gradient descent faster and more stable.
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])

    if use_augmentation:
        # Small random rotation, shift, and zoom help the model generalize to
        # real-world handwritten digits uploaded by users.
        train_transform = transforms.Compose([
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.88, 1.12),
            ),
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ])
    else:
        train_transform = test_transform

    train_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=train_transform,
    )
    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=test_transform,
    )

    # Shuffle training data each epoch so the model does not learn image order.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # Keep test data in fixed order because we only measure performance on it.
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def train_one_epoch(model, train_loader, loss_function, optimizer):
    """Train the model for one full pass (epoch) over the training dataset."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in train_loader:
        # Step 1: Clear old gradients from the previous batch.
        optimizer.zero_grad()

        # Step 2: Forward propagation - compute predicted scores for each digit.
        outputs = model(images)

        # Step 3: Calculate how wrong the predictions are compared to actual labels.
        loss = loss_function(outputs, labels)

        # Step 4: Backpropagation - compute gradients for every weight.
        loss.backward()

        # Step 5: Update model weights using Adam optimizer.
        optimizer.step()

        batch_size = labels.size(0)
        total_loss = total_loss + loss.item() * batch_size
        total_samples = total_samples + batch_size

    average_training_loss = total_loss / total_samples
    return average_training_loss


def evaluate_on_test_data(model, test_loader, loss_function):
    """Measure model loss and classification metrics on the testing dataset."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    actual_labels = []
    predicted_labels = []

    # Turn off gradient calculations during evaluation to save memory and time.
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = loss_function(outputs, labels)

            batch_size = labels.size(0)
            total_loss = total_loss + loss.item() * batch_size
            total_samples = total_samples + batch_size

            # Pick the digit (0-9) with the highest output score.
            _, predictions = torch.max(outputs, dim=1)
            actual_labels.extend(labels.numpy().tolist())
            predicted_labels.extend(predictions.numpy().tolist())

    average_testing_loss = total_loss / total_samples
    testing_accuracy = accuracy_score(actual_labels, predicted_labels)
    precision = precision_score(actual_labels, predicted_labels, average="macro")
    recall = recall_score(actual_labels, predicted_labels, average="macro")
    f1 = f1_score(actual_labels, predicted_labels, average="macro")

    metrics = {
        "testing_loss": average_testing_loss,
        "testing_accuracy": testing_accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }
    return metrics


def run_experiment(config, train_loader, test_loader):
    """Train one model configuration, evaluate it, and track everything in MLflow."""
    # Reset random seeds so every experiment starts fairly and reproducibly.
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    experiment_name = config["name"]
    learning_rate = config["learning_rate"]
    epochs = config["epochs"]
    hidden_size_1 = config["hidden_size_1"]
    hidden_size_2 = config["hidden_size_2"]
    use_augmentation = config["use_augmentation"]
    hidden_layers_text = f"{hidden_size_1}, {hidden_size_2}"
    if use_augmentation:
        augmentation_text = "RandomAffine(deg=12, translate=0.08, scale=0.88-1.12)"
    else:
        augmentation_text = "None"

    print("\n" + "=" * 60)
    print(f"Starting {experiment_name}")
    print(
        f"Learning Rate: {learning_rate} | Epochs: {epochs} | "
        f"Hidden Layers: {hidden_layers_text} | Batch Size: {BATCH_SIZE} | "
        f"Augmentation: {augmentation_text}"
    )
    print("=" * 60)

    # Initialize the neural network, loss function, and optimizer.
    model = DigitClassifier(
        hidden_size_1=hidden_size_1,
        hidden_size_2=hidden_size_2,
    )
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    with mlflow.start_run(run_name=experiment_name) as active_run:
        run_id = active_run.info.run_id

        # Log all hyperparameters and setup choices to MLflow.
        mlflow.log_params({
            "learning_rate": learning_rate,
            "epochs": epochs,
            "batch_size": BATCH_SIZE,
            "hidden_layer_1": hidden_size_1,
            "hidden_layer_2": hidden_size_2,
            "hidden_layers": hidden_layers_text,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "data_augmentation": augmentation_text,
        })

        # Train for the chosen number of epochs and log training loss each epoch.
        last_training_loss = 0.0
        for epoch in range(1, epochs + 1):
            training_loss = train_one_epoch(
                model,
                train_loader,
                loss_function,
                optimizer,
            )
            last_training_loss = training_loss
            print(f"Epoch [{epoch}/{epochs}] - Training Loss: {training_loss:.4f}")
            mlflow.log_metric("training_loss", training_loss, step=epoch)

        # Evaluate the trained model on the unseen MNIST testing dataset.
        metrics = evaluate_on_test_data(model, test_loader, loss_function)

        print(
            f"Test Loss: {metrics['testing_loss']:.4f} | "
            f"Test Accuracy: {metrics['testing_accuracy'] * 100:.2f}% | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1-Score: {metrics['f1_score']:.4f}"
        )

        # Log final testing metrics to MLflow.
        mlflow.log_metrics({
            "testing_loss": metrics["testing_loss"],
            "testing_accuracy": metrics["testing_accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
        })

        # Log the trained PyTorch model as an MLflow artifact for this run.
        # MLflow 3 uses PyTorch's traced 'pt2' format, which needs an example input.
        # A batch of 2 keeps the batch dimension flexible for single or batch inference.
        input_example = np.zeros((2, 1, 28, 28), dtype=np.float32)
        logged_model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=input_example,
        )
        model_uri = logged_model_info.model_uri

    result = {
        "experiment_name": experiment_name,
        "run_id": run_id,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "hidden_size_1": hidden_size_1,
        "hidden_size_2": hidden_size_2,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "data_augmentation": augmentation_text,
        "final_training_loss": last_training_loss,
        "testing_loss": metrics["testing_loss"],
        "testing_accuracy": metrics["testing_accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "model_uri": model_uri,
        "model": model,
    }
    return result


def print_comparison_table(results):
    """Print a side-by-side summary of all hyperparameter experiments."""
    print("\n" + "=" * 101)
    print("Experiment Comparison Summary")
    print("=" * 101)
    print(
        f"{'Experiment':<40} {'LR':<8} {'Epochs':<7} {'Layers':<10} "
        f"{'Test Loss':<10} {'Accuracy':<10} {'F1':<8}"
    )
    print("-" * 101)

    for result in results:
        layers_text = f"{result['hidden_size_1']}, {result['hidden_size_2']}"
        print(
            f"{result['experiment_name']:<40} "
            f"{result['learning_rate']:<8} "
            f"{result['epochs']:<7} "
            f"{layers_text:<10} "
            f"{result['testing_loss']:<10.4f} "
            f"{result['testing_accuracy'] * 100:<9.2f}% "
            f"{result['f1_score']:<8.4f}"
        )
    print("=" * 101)


def find_best_experiment(results):
    """Find the experiment with the highest testing accuracy."""
    best_result = results[0]
    for result in results:
        if result["testing_accuracy"] > best_result["testing_accuracy"]:
            best_result = result
    return best_result


def save_best_model(best_result):
    """Save the best model locally and register it in MLflow Model Registry."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Save trained weights locally for fast loading in evaluate.py and app.py.
    torch.save(best_result["model"].state_dict(), BEST_MODEL_PATH)

    # Save metadata (architecture and metrics) so predict.py can rebuild the model.
    model_info = {
        "experiment_name": best_result["experiment_name"],
        "run_id": best_result["run_id"],
        "learning_rate": best_result["learning_rate"],
        "epochs": best_result["epochs"],
        "batch_size": best_result["batch_size"],
        "hidden_size_1": best_result["hidden_size_1"],
        "hidden_size_2": best_result["hidden_size_2"],
        "optimizer": best_result["optimizer"],
        "loss_function": best_result["loss_function"],
        "data_augmentation": best_result["data_augmentation"],
        "final_training_loss": best_result["final_training_loss"],
        "testing_loss": best_result["testing_loss"],
        "testing_accuracy": best_result["testing_accuracy"],
        "precision": best_result["precision"],
        "recall": best_result["recall"],
        "f1_score": best_result["f1_score"],
        "model_uri": best_result["model_uri"],
        "registered_model_name": REGISTERED_MODEL_NAME,
    }

    with open(MODEL_INFO_PATH, "w", encoding="utf-8") as info_file:
        json.dump(model_info, info_file, indent=4)

    # Register the best model inside MLflow's Model Registry.
    mlflow.register_model(
        model_uri=best_result["model_uri"],
        name=REGISTERED_MODEL_NAME,
    )

    print(f"\nSaved best model weights to: {BEST_MODEL_PATH}")
    print(f"Saved best model info to:    {MODEL_INFO_PATH}")
    print(f"Registered MLflow model:     {REGISTERED_MODEL_NAME}")


def main():
    """Configure MLflow, load MNIST, run all experiments, and save the best model."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(MLFLOW_ARTIFACTS_DIR, exist_ok=True)

    # Point MLflow to a local SQLite database inside the project folder.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Create or load the MLflow experiment with a clean local artifact folder.
    existing_experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if existing_experiment is None:
        mlflow.create_experiment(
            name=MLFLOW_EXPERIMENT_NAME,
            artifact_location=Path(MLFLOW_ARTIFACTS_DIR).as_uri(),
        )
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print("Downloading and loading MNIST dataset...")
    standard_train_loader, test_loader = load_mnist_data(
        batch_size=BATCH_SIZE,
        use_augmentation=False,
    )
    augmented_train_loader, _ = load_mnist_data(
        batch_size=BATCH_SIZE,
        use_augmentation=True,
    )
    print(
        f"Training images: {len(standard_train_loader.dataset)} | "
        f"Testing images: {len(test_loader.dataset)}"
    )

    all_results = []
    for experiment_config in EXPERIMENTS:
        if experiment_config["use_augmentation"]:
            selected_train_loader = augmented_train_loader
        else:
            selected_train_loader = standard_train_loader
        result = run_experiment(experiment_config, selected_train_loader, test_loader)
        all_results.append(result)

    print_comparison_table(all_results)

    best_result = find_best_experiment(all_results)
    print(
        f"\nBest Experiment: {best_result['experiment_name']} "
        f"(Test Accuracy: {best_result['testing_accuracy'] * 100:.2f}%)"
    )

    save_best_model(best_result)

    print("\nTraining complete! Next steps:")
    print("  1. Evaluate best model:  python evaluate.py")
    print("  2. Open MLflow UI:       mlflow ui --backend-store-uri sqlite:///mlflow.db")
    print("  3. Launch Streamlit app: streamlit run app.py")


if __name__ == "__main__":
    main()
