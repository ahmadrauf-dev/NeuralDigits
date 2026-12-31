# Handwritten Digit Recognition Using PyTorch and MLflow

A beginner-friendly machine learning project that recognizes handwritten digits (0–9) from the MNIST dataset using a simple Artificial Neural Network (ANN) built with **PyTorch**, tracked with **MLflow**, evaluated with **Scikit-learn** and **Matplotlib**, and served through a simple **Streamlit** web application.

This project is written for clarity and readability so every line of code can be easily understood and explained during a university viva.

---

## 1. Project Introduction

Recognizing handwritten digits is one of the classic introductory problems in machine learning and computer vision. Given a grayscale image of a single digit written by hand, the goal is to predict which digit from `0` to `9` it represents.

In this project:
- A PyTorch Artificial Neural Network learns patterns directly from 60,000 labeled MNIST training images.
- Five manual hyperparameter tuning experiments are executed and tracked using MLflow.
- The best-performing model is selected automatically based on testing accuracy, saved locally, and registered in MLflow's Model Registry.
- An evaluation script computes detailed metrics and plots a confusion matrix along with sample predictions.
- A Streamlit app lets you upload a digit image and view the predicted digit and probabilities for all 10 classes.

---

## 2. Project Objectives

- Load and preprocess the MNIST dataset automatically with `torchvision.datasets.MNIST`.
- Build a simple fully connected Artificial Neural Network (ANN) using PyTorch.
- Train and evaluate the model with a clear, readable training loop.
- Perform manual hyperparameter tuning across five configurations.
- Track all parameters, metrics, and trained models using MLflow.
- Compare experiments and save/register the best-performing model.
- Evaluate the best model using accuracy, precision, recall, F1-score, and a confusion matrix.
- Make predictions on new images from both the command line and a Streamlit frontend.

---

## 3. Technologies Used

- **Python** — Core programming language
- **PyTorch** — Neural network, loss function, optimizer, training, and inference
- **Torchvision** — Downloading MNIST and applying image preprocessing transforms
- **NumPy** — Array handling and selecting the highest-probability digit
- **Matplotlib** — Confusion matrix, sample predictions, and probability bar chart
- **Scikit-learn** — Accuracy, precision, recall, F1-score, and confusion matrix calculations
- **MLflow** — Tracking parameters, metrics, models, and registering the best model
- **Streamlit** — Interactive web interface for uploading images and viewing predictions
- **Pillow (PIL)** — Reading, converting to grayscale, inverting (optional), and resizing images

---

## 4. Dataset Description

This project uses the **MNIST (Modified National Institute of Standards and Technology)** handwritten digit dataset:

- **Training images:** 60,000
- **Testing images:** 10,000
- **Image size:** 28 × 28 pixels
- **Color mode:** Grayscale (1 channel; pixel values from `0` to `255`)
- **Classes:** 10 digits (`0` through `9`)
- **Format:** White (bright) digits drawn on a black (dark) background

### Preprocessing Steps and Why Each Is Necessary

1. **`transforms.ToTensor()`**
   - Converts each PIL image into a numeric PyTorch tensor of shape `(1, 28, 28)`.
   - Scales integer pixel values from `[0, 255]` down to floating-point values in `[0.0, 1.0]`.
   - *Why:* Neural networks perform mathematical operations on tensors, and smaller input values keep training numerically stable.

2. **`transforms.Normalize((0.1307,), (0.3081,))`**
   - Subtracts the MNIST training mean (`0.1307`) and divides by the MNIST standard deviation (`0.3081`):
     $$\text{normalized} = \frac{\text{pixel} - 0.1307}{0.3081}$$
   - *Why:* Centering pixel values around zero with consistent spread helps gradient descent converge faster and more smoothly.

3. **`DataLoader` with `batch_size=64`**
   - Groups images into mini-batches of 64 images instead of feeding all 60,000 images at once.
   - Shuffles the training dataset (`shuffle=True`) every epoch so the model does not memorize image order.
   - Keeps the test dataset unshuffled (`shuffle=False`) because we only evaluate performance on it.
   - *Why:* Mini-batches reduce memory usage and allow weights to update many times per epoch.

---

## 5. Neural Network Architecture

The model is defined in `model.py` as `DigitClassifier`, a simple feed-forward Artificial Neural Network (no CNNs or pretrained models):

| Layer | Type | Input Size | Output Size | Activation |
|---|---|---:|---:|---|
| Flatten | `nn.Flatten()` | `1 × 28 × 28` | `784` | None |
| Hidden Layer 1 | `nn.Linear()` | `784` | `128` (or `256` in Exp 5) | `nn.ReLU()` |
| Hidden Layer 2 | `nn.Linear()` | `128` (or `256`) | `64` (or `128` in Exp 5) | `nn.ReLU()` |
| Output Layer | `nn.Linear()` | `64` (or `128`) | `10` | Raw logits |

- **Loss function:** `nn.CrossEntropyLoss()` (applies Softmax internally to the 10 raw output scores and measures classification error).
- **Optimizer:** `torch.optim.Adam()` (updates network weights using adaptive learning rates).

---

## 6. How the Model Works

1. A `28 × 28` grayscale image is flattened into a vector of `784` pixel values.
2. Each neuron in Hidden Layer 1 computes a weighted sum of those 784 values plus a bias, then applies **ReLU** ($\max(0, x)$) to introduce non-linearity.
3. Hidden Layer 2 combines those intermediate features into higher-level digit patterns and applies **ReLU** again.
4. The Output Layer produces 10 raw scores (logits), one for each digit `0`–`9`.
5. During **training**, `nn.CrossEntropyLoss()` compares the scores against the true digit label.
6. During **prediction**, `torch.softmax()` converts the 10 scores into probabilities that sum to 100%, and the digit with the highest probability is returned.

---

## 7. Training Procedure (`train.py`)

For every batch inside each epoch, the training loop performs five standard PyTorch steps:

1. `optimizer.zero_grad()` — Clear gradients accumulated from the previous batch.
2. `outputs = model(images)` — **Forward propagation** to compute predicted digit scores.
3. `loss = loss_function(outputs, labels)` — Measure how wrong the predictions are.
4. `loss.backward()` — **Backpropagation** to compute gradients of the loss with respect to every weight.
5. `optimizer.step()` — Update model weights to reduce the loss.

After each epoch, the average training loss is printed and logged to MLflow. After all epochs finish, the model is evaluated on the 10,000 unseen test images using `torch.no_grad()`.

---

## 8. Hyperparameter Tuning

Six manual experiments are executed in `train.py` with different combinations of **learning rate**, **epochs**, **hidden layer sizes**, and **data augmentation** (all using `batch_size=64`, `Adam`, and `CrossEntropyLoss`):

| Experiment | Learning Rate | Epochs | Hidden Layers | Augmentation | Test Loss | Test Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| Experiment 1 | 0.01 | 5 | 128, 64 | None | 0.1965 | 95.21% | 0.9541 | 0.9513 | 0.9521 |
| Experiment 2 | 0.001 | 5 | 128, 64 | None | 0.0940 | 97.30% | 0.9732 | 0.9728 | 0.9728 |
| Experiment 3 | 0.001 | 10 | 128, 64 | None | 0.0871 | 97.84% | 0.9781 | 0.9783 | 0.9781 |
| Experiment 4 | 0.0005 | 10 | 128, 64 | None | 0.0810 | 97.72% | 0.9773 | 0.9769 | 0.9771 |
| Experiment 5 | 0.001 | 10 | 256, 128 | None | 0.0818 | 98.02% | 0.9801 | 0.9800 | 0.9800 |
| **Experiment 6 (Best)** | **0.001** | **15** | **256, 128** | **`RandomAffine`** | **0.0507** | **98.31%** | **0.9829** | **0.9831** | **0.9829** |

**Key Observations:**
- `lr=0.01` (Experiment 1) is too large and updates weights too aggressively, resulting in the lowest accuracy (`95.21%`).
- Lowering the learning rate to `0.001` (Experiment 2) immediately improves accuracy to `97.30%`.
- Training for 10 epochs instead of 5 (Experiment 3) raises accuracy further to `97.84%`.
- A smaller learning rate of `0.0005` (Experiment 4) lowers test loss (`0.0810`) with `97.72%` accuracy.
- Increasing the hidden layers to `256, 128` (Experiment 5) raises accuracy to `98.02%`.
- Adding mild data augmentation (`RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.88, 1.12))`) in Experiment 6 lowers test loss dramatically (`0.0818` → **`0.0507`**), achieves the best clean test accuracy (**`98.31%`**), and strongly improves accuracy on tilted and shifted real-world images (e.g., `±15°` rotated digits improved from `93%` to `99%`).

### Key Viva Terms

- **Epoch:** One complete pass over all 60,000 training images.
- **Batch:** A small subset of images (64 here) processed together before updating weights.
- **Learning rate:** Controls how big each weight update step is (too large can overshoot; too small trains slowly).
- **Hyperparameter tuning:** Testing different training configurations systematically to find the model that generalizes best to unseen test data.

---

## 9. MLflow Experiment Tracking

MLflow tracks all experiments under the experiment name **`Handwritten_Digit_Recognition`**, backed by a local SQLite database (`mlflow.db`) and local artifact storage (`mlruns/`).

For **every** experiment, MLflow logs:
- **Parameters:** `learning_rate`, `epochs`, `batch_size`, `hidden_layer_1`, `hidden_layer_2`, `hidden_layers`, `optimizer`, `loss_function`, `data_augmentation`
- **Metrics:** `training_loss` (after every epoch), `testing_loss`, `testing_accuracy`, `precision`, `recall`, `f1_score`
- **Model Artifact:** The trained PyTorch model logged with `mlflow.pytorch.log_model()`

After all six experiments complete:
1. Testing accuracies are compared side by side.
2. The highest-accuracy model is saved locally to `models/best_model.pth` with metadata in `models/best_model_info.json`.
3. The best model is registered in the MLflow Model Registry under **`Handwritten_Digit_Recognition_Best_Model`**.

---

## 10. Evaluation Metrics (`evaluate.py`)

`evaluate.py` evaluates the best model on the 10,000 MNIST test images and computes:

- **Accuracy:** Percentage of all test images predicted correctly.
- **Precision (macro):** Out of images predicted as digit `d`, how many truly were `d` (averaged equally across 0–9).
- **Recall (macro):** Out of all true images of digit `d`, how many the model correctly found (averaged equally across 0–9).
- **F1-Score (macro):** Harmonic mean of precision and recall, balancing both metrics.
- **Confusion Matrix:** A `10 × 10` table where rows are actual digits, columns are predicted digits, diagonal cells are correct predictions, and off-diagonal cells show mistakes.

It also saves and displays two Matplotlib figures:
- `models/confusion_matrix.png`
- `models/sample_predictions.png` (10 MNIST test images showing actual vs. predicted labels)

---

## 11. Project Structure

```text
Handwritten-Digit-Recognition/
├── data/                # MNIST dataset (downloaded automatically)
├── models/              # Best model weights, metadata JSON, and evaluation plots
├── model.py             # PyTorch ANN architecture (DigitClassifier)
├── train.py             # Training loop, 5 tuning experiments, MLflow tracking
├── evaluate.py          # Full evaluation metrics, confusion matrix, sample plots
├── predict.py           # Image preprocessing and single-image prediction helper
├── app.py               # Streamlit web frontend
├── requirements.txt     # Required Python packages
└── README.md            # Project documentation
```

When `train.py` runs, MLflow also creates `mlflow.db` and `mlruns/` inside this folder to store tracked experiments and model artifacts.

---

## 12. Installation (Ubuntu Linux)

Open a terminal and navigate into the project folder:

```bash
cd Handwritten-Digit-Recognition
```

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required packages (`requirements.txt` includes the CPU-only PyTorch index so downloads stay small on laptops and Streamlit Community Cloud):

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(If you have an NVIDIA GPU with CUDA drivers installed, remove the `--extra-index-url` line from `requirements.txt` before running `pip install -r requirements.txt`.)*

---

## 13. Running the Project

### Step 1: Run Training and Track Five Experiments in MLflow

```bash
python train.py
```

This downloads MNIST into `data/`, trains all 5 configurations, logs everything to MLflow, prints a comparison table, saves the best model to `models/best_model.pth`, and registers it in MLflow.

### Step 2: Evaluate the Best Model

```bash
python evaluate.py
```

Prints accuracy, precision, recall, F1-score, and the confusion matrix, and saves plots to `models/confusion_matrix.png` and `models/sample_predictions.png`.

### Step 3: Open the MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open your browser at `http://127.0.0.1:5000` and click the **`Handwritten_Digit_Recognition`** experiment to inspect all five runs, compare metrics and parameters, view epoch-by-epoch training loss curves, and inspect the logged and registered models.

### Step 4: Predict a Single Image from the Command Line (Optional)

```bash
python predict.py path/to/digit.png
```

If your image has a dark digit on a white background, add `--invert`:

```bash
python predict.py path/to/digit.png --invert
```

### Step 5: Launch the Streamlit Web Application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`), upload a handwritten digit image (`PNG`, `JPG`, or `JPEG`), check the color-invert box if the digit is dark on a white background, and inspect the predicted digit and probability chart for digits `0`–`9`.
