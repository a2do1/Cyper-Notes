import numpy as np


# =============================================================
# Logistic Regression – implemented from scratch
# =============================================================
# Theory (Binary Classification):
#   Model:   ŷ = sigmoid(X · w + b)
#            sigmoid(z) = 1 / (1 + exp(-z))
#
#   Loss (Binary Cross-Entropy):
#     L = -[y * log(ŷ) + (1-y) * log(1-ŷ)]
#
#   Gradients:
#     dL/dw = (1/n) * Xᵀ · (ŷ - y)
#     dL/db = (1/n) * Σ (ŷ - y)
#
#   Update rule (Gradient Descent):
#     w ← w - lr * dL/dw
#     b ← b - lr * dL/db
#
# Steps:
#   1. Initialize weights w=0 and bias b=0.
#   2. Forward pass: compute predictions with sigmoid.
#   3. Compute gradients of the loss w.r.t. w and b.
#   4. Update w and b using the gradients (gradient descent).
#   5. Repeat for `n_iterations` epochs.
#   6. At inference: predict 1 if sigmoid(Xw+b) >= 0.5, else 0.
# =============================================================


class LogisticRegressionClassifier:
    def __init__(self, learning_rate=0.1, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    @staticmethod
    def _sigmoid(z):
        """
        Sigmoid activation: maps any real number to (0, 1).
        Clips z to prevent overflow in exp.
        """
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        """
        Train via mini-batch gradient descent.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)  -- binary labels {0, 1}
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        n_samples, n_features = X.shape

        # Step 1: Initialize parameters to zero
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # Steps 2-5: Gradient descent loop
        for iteration in range(self.n_iterations):

            # --- Forward pass ---
            # Linear combination: z = X·w + b
            z = X.dot(self.weights) + self.bias
            # Predicted probabilities via sigmoid
            y_hat = self._sigmoid(z)          # shape (n_samples,)

            # --- Compute gradients ---
            # Error signal: difference between predictions and true labels
            error = y_hat - y                 # shape (n_samples,)

            # Gradient w.r.t. weights (average over all samples)
            dw = X.T.dot(error) / n_samples   # shape (n_features,)
            # Gradient w.r.t. bias
            db = error.mean()

            # --- Parameter update (gradient descent) ---
            self.weights -= self.lr * dw
            self.bias    -= self.lr * db

    def predict_proba(self, X):
        """Return probability of class 1 for each sample."""
        X = np.array(X, dtype=np.float64)
        return self._sigmoid(X.dot(self.weights) + self.bias)

    def predict(self, X):
        """
        Predict class labels.
        Threshold at 0.5: if P(y=1|x) >= 0.5 → class 1, else class 0.

        Returns
        -------
        predictions : ndarray, shape (n_samples,)
        """
        return (self.predict_proba(X) >= 0.5).astype(int)


# ------------------------------------------------------------------
# Public API used by main.py
# ------------------------------------------------------------------

def train(X_train, y_train):
    """Train and return a LogisticRegressionClassifier."""
    model = LogisticRegressionClassifier(learning_rate=0.1, n_iterations=1000)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Print accuracy and return it."""
    y_test = np.array(y_test)
    predictions = model.predict(X_test)
    acc = np.mean(predictions == y_test)
    print(f"Logistic Regression Accuracy: {acc:.4f}")
    return acc
