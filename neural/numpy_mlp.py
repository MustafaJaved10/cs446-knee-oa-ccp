"""
CS446 Member 3 Gate 1: NumPy MLP from scratch.

WHAT this file is:
    A small Multi-Layer Perceptron (MLP) written only with NumPy.
    Architecture: input -> hidden layer with ReLU -> 5 output grades.

WHY we are making it:
    Sir requires M-7 ANN/MLP from scratch with backpropagation and
    numerical gradient checking. Later, the same idea will be used on
    Member 1 handcrafted features for KL grades 0-4.

IMPORTANT:
    This first run uses small synthetic practice data, not knee X-rays.
    Final training must wait for Member 1's frozen split.
"""

import numpy as np


class NumpyMLP:
    """One-hidden-layer neural network for 5-class classification."""

    def __init__(self, input_dim, hidden_dim=32, output_dim=5, seed=42, l2=1e-4):
        rng = np.random.default_rng(seed)
        self.l2 = l2

        # He initialization: good starting weights for ReLU.
        # Why: if weights start too big/small, learning becomes unstable.
        self.W1 = rng.normal(0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, output_dim))
        self.b2 = np.zeros(output_dim)

    @staticmethod
    def relu(z):
        """ReLU activation: keep positive values, make negative values zero."""
        return np.maximum(0, z)

    @staticmethod
    def softmax(z):
        """Convert 5 raw scores into 5 probabilities that add up to 1."""
        z = z - np.max(z, axis=1, keepdims=True)  # numerical stability
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        """Forward pass: input -> hidden layer -> grade probabilities."""
        z1 = X @ self.W1 + self.b1
        a1 = self.relu(z1)
        z2 = a1 @ self.W2 + self.b2
        probs = self.softmax(z2)
        cache = (X, z1, a1, probs)
        return probs, cache

    def loss(self, X, y):
        """Cross-entropy loss + small L2 penalty.

        Why cross-entropy: it punishes the model strongly when it gives
        low probability to the correct KL grade.
        """
        probs, _ = self.forward(X)
        n = X.shape[0]
        correct_probs = probs[np.arange(n), y]
        data_loss = -np.mean(np.log(correct_probs + 1e-12))
        reg_loss = 0.5 * self.l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return data_loss + reg_loss

    def backward(self, cache, y):
        """Backpropagation: calculate how each weight should change."""
        X, z1, a1, probs = cache
        n = X.shape[0]

        # Gradient of softmax + cross-entropy has this simple form.
        dz2 = probs.copy()
        dz2[np.arange(n), y] -= 1
        dz2 /= n

        dW2 = a1.T @ dz2 + self.l2 * self.W2
        db2 = np.sum(dz2, axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)  # ReLU derivative
        dW1 = X.T @ dz1 + self.l2 * self.W1
        db1 = np.sum(dz1, axis=0)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def train_step(self, X, y, learning_rate=0.05):
        """One full-batch gradient-descent update."""
        _, cache = self.forward(X)
        grads = self.backward(cache, y)
        self.W1 -= learning_rate * grads["W1"]
        self.b1 -= learning_rate * grads["b1"]
        self.W2 -= learning_rate * grads["W2"]
        self.b2 -= learning_rate * grads["b2"]
        return grads

    def predict(self, X):
        probs, _ = self.forward(X)
        return np.argmax(probs, axis=1)


def gradient_check():
    """Compare backpropagation gradients with numerical gradients.

    Why: this proves our backpropagation maths is correct.
    Relative error should be very small, ideally below 1e-6.
    """
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 4))
    y = np.array([0, 1, 2, 3, 4, 2])
    model = NumpyMLP(input_dim=4, hidden_dim=5, output_dim=5, seed=3, l2=1e-4)

    _, cache = model.forward(X)
    analytic = model.backward(cache, y)

    epsilon = 1e-5
    max_rel_error = 0.0

    for name in ["W1", "b1", "W2", "b2"]:
        param = getattr(model, name)
        numeric = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            old_value = param[idx]

            param[idx] = old_value + epsilon
            loss_plus = model.loss(X, y)
            param[idx] = old_value - epsilon
            loss_minus = model.loss(X, y)
            param[idx] = old_value

            numeric[idx] = (loss_plus - loss_minus) / (2 * epsilon)
            it.iternext()

        numerator = np.linalg.norm(analytic[name] - numeric)
        denominator = np.linalg.norm(analytic[name]) + np.linalg.norm(numeric) + 1e-12
        rel_error = numerator / denominator
        max_rel_error = max(max_rel_error, rel_error)
        print(f"Gradient check {name}: relative error = {rel_error:.3e}")

    print(f"Gradient check max relative error = {max_rel_error:.3e}")
    if max_rel_error < 1e-6:
        print("GRADIENT CHECK PASSED")
    else:
        print("GRADIENT CHECK FAILED - do not continue, check backpropagation")
    return max_rel_error


def make_practice_data(seed=42):
    """Make synthetic 5-class data.

    Why synthetic first: we can prove the MLP learns before using real
    knee features. Each class has a different centre in 20 dimensions.
    """
    rng = np.random.default_rng(seed)
    input_dim = 20
    samples_per_class = 120
    centres = rng.normal(0, 2.0, size=(5, input_dim))

    X_list, y_list = [], []
    for grade in range(5):
        X_list.append(centres[grade] + rng.normal(0, 1.0, size=(samples_per_class, input_dim)))
        y_list.append(np.full(samples_per_class, grade))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    # Shuffle, then split 80% train / 20% test.
    order = rng.permutation(len(y))
    X, y = X[order], y[order]
    split = int(0.8 * len(y))
    return X[:split], y[:split], X[split:], y[split:]


def accuracy(model, X, y):
    return np.mean(model.predict(X) == y)


def main():
    print("CS446 Member 3 Gate 1 - NumPy MLP from scratch")
    print("Step 1: gradient check")
    gradient_check()

    print("\nStep 2: train on synthetic practice data")
    X_train, y_train, X_test, y_test = make_practice_data()
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    model = NumpyMLP(input_dim=X_train.shape[1], hidden_dim=32, output_dim=5, seed=42)
    print(f"Initial train loss: {model.loss(X_train, y_train):.4f}")
    print(f"Initial train accuracy: {accuracy(model, X_train, y_train):.4f}")

    for epoch in range(1, 301):
        model.train_step(X_train, y_train, learning_rate=0.05)
        if epoch in (50, 100, 200, 300):
            print(
                f"Epoch {epoch}: loss={model.loss(X_train, y_train):.4f}, "
                f"train_acc={accuracy(model, X_train, y_train):.4f}, "
                f"test_acc={accuracy(model, X_test, y_test):.4f}"
            )

    print("\nGate 1 success means:")
    print("1. Gradient check passed with very small relative error.")
    print("2. Loss decreased during training.")
    print("3. Test accuracy is much better than random guessing (0.20 for 5 classes).")


if __name__ == "__main__":
    main()