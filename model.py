import torch.nn as nn


class DigitClassifier(nn.Module):
    """Simple Artificial Neural Network (ANN) for MNIST digit classification."""

    def __init__(self, hidden_size_1=128, hidden_size_2=64):
        super(DigitClassifier, self).__init__()

        # Convert a 28 x 28 image grid into a flat list of 784 numbers.
        self.flatten = nn.Flatten()

        # First hidden layer: 784 input pixels connected to hidden_size_1 neurons.
        self.hidden_layer_1 = nn.Linear(28 * 28, hidden_size_1)
        self.relu_1 = nn.ReLU()

        # Second hidden layer: connects hidden_size_1 neurons to hidden_size_2 neurons.
        self.hidden_layer_2 = nn.Linear(hidden_size_1, hidden_size_2)
        self.relu_2 = nn.ReLU()

        # Output layer: 10 neurons, one raw score (logit) for each digit from 0 to 9.
        self.output_layer = nn.Linear(hidden_size_2, 10)

    def forward(self, image_batch):
        """Run forward propagation on a batch of images."""
        # Step 1: Flatten each 1 x 28 x 28 image into 784 features.
        features = self.flatten(image_batch)

        # Step 2: Pass features through Hidden Layer 1 and ReLU activation.
        features = self.hidden_layer_1(features)
        features = self.relu_1(features)

        # Step 3: Pass features through Hidden Layer 2 and ReLU activation.
        features = self.hidden_layer_2(features)
        features = self.relu_2(features)

        # Step 4: Produce 10 raw class scores (logits).
        # Softmax is not applied here because nn.CrossEntropyLoss() applies it internally.
        output_scores = self.output_layer(features)
        return output_scores
