import numpy as np


# =============================================================
# Support Vector Machine (Linear SVM) – implemented from scratch
# =============================================================
# Theory (Hard / Soft Margin SVM with Hinge Loss):
#
#   We seek a hyperplane  f(x) = w·x + b = 0  that separates
#   two classes with the maximum margin.
#
#   Labels are encoded as  y ∈ {-1, +1}.
#
#   Objective (soft-margin, regularised):
#     Minimise:  (λ/2)||w||²  +  (1/n) Σ max(0, 1 - yᵢ(w·xᵢ + b))
#                ^regulariser^    ^------- hinge loss ------------^
#
#   Hinge Loss:
#     • If the sample is correctly classified with margin ≥ 1
#       → loss = 0  (no penalty).
#     • Otherwise → loss = 1 - y·f(x)  (proportional to violation).
#
#   Gradients (Stochastic Gradient Descent, one sample at a time):
#     Condition: yᵢ(w·xᵢ + b) >= 1  (correctly classified, no update)
#         dw = λw          (only regularisation)
#         db = 0
#     Condition: yᵢ(w·xᵢ + b) < 1  (margin violation)
#         dw = λw - yᵢ·xᵢ
#         db = -yᵢ
#
#   Update rule:
#     w ← w - lr * dw
#     b ← b - lr * db
#
# Steps:
#   1. Recode labels 0 → -1, keep 1 as +1.
#   2. Initialise w=0, b=0.
#   3. For each epoch, shuffle data and iterate sample by sample.
#   4. For each sample compute the hinge condition and update w & b.
#   5. At inference: predict sign(w·x + b) → map back to {0, 1}.
# =============================================================


class SVMClassifier:
    def __init__(self, learning_rate=0.001, lambda_param=0.01,
                 n_iterations=1000):
        """
        Parameters
        ----------
        learning_rate : float – SGD step size.
        lambda_param  : float – L2 regularisation strength.
        n_iterations  : int   – number of passes over the training data.
        """
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        """
        Train the SVM using Stochastic Gradient Descent (SGD).

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)  -- binary labels {0, 1}
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y)

        # Step 1: Recode labels from {0, 1} to {-1, +1}
        y_pm = np.where(y == 1, 1, -1).astype(np.float64)

        n_samples, n_features = X.shape

        # Step 2: Initialise weights and bias to zero
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        rng = np.random.default_rng(seed=42)

        # Steps 3-4: SGD over epochs
        for epoch in range(self.n_iterations):
            # Shuffle samples each epoch to improve convergence
            indices = rng.permutation(n_samples)

            for i in indices:
                xi = X[i]
                yi = y_pm[i]

                # Hinge condition: check if sample is correctly
                # classified AND lies outside or on the margin.
                decision = yi * (xi.dot(self.weights) + self.bias)

                if decision >= 1:
                    # --- No margin violation ---
                    # Gradient comes from regularisation only
                    dw = self.lambda_param * self.weights
                    db = 0.0
                else:
                    # --- Margin violation (hinge loss active) ---
                    dw = self.lambda_param * self.weights - yi * xi
                    db = -yi

                # Update parameters
                self.weights -= self.lr * dw
                self.bias    -= self.lr * db

    def _decision_function(self, X):
        """Compute raw scores w·x + b for all samples."""
        return X.dot(self.weights) + self.bias

    def predict(self, X):
        """
        Predict class labels.
        sign(w·x + b) ≥ 0 → class 1, else class 0.

        Returns
        -------
        predictions : ndarray, shape (n_samples,)  -- values in {0, 1}
        """
        X = np.array(X, dtype=np.float64)
        scores = self._decision_function(X)
        # Map +1 → 1, -1 → 0
        return (np.sign(scores) == 1).astype(int)


# ------------------------------------------------------------------
# Public API used by main.py
# ------------------------------------------------------------------

def train(X_train, y_train):
    """Train and return a linear SVMClassifier."""
    model = SVMClassifier(learning_rate=0.001,
                          lambda_param=0.01,
                          n_iterations=1000)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Print accuracy and return it."""
    y_test = np.array(y_test)
    predictions = model.predict(X_test)
    acc = np.mean(predictions == y_test)
    print(f"SVM Accuracy: {acc:.4f}")
    return acc
