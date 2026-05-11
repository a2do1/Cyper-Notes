import numpy as np
from collections import Counter


# =============================================================
# K-Nearest Neighbours (KNN) – implemented from scratch
# =============================================================
# Theory:
#   KNN is a lazy (instance-based) classifier — it memorises
#   the entire training set and defers computation to prediction.
#
#   To classify a new point x:
#     1. Compute the Euclidean distance from x to every training
#        sample:
#            dist(x, xᵢ) = sqrt( Σ (xⱼ - xᵢⱼ)² )
#     2. Select the K training samples with the smallest distances
#        (the K nearest neighbours).
#     3. Take a majority vote of their labels → predicted class.
#
# Complexity:
#   Training  : O(1)  — just store the data.
#   Prediction: O(n * d) per sample, where n = training size,
#               d = number of features.
#
# Optimisation used here:
#   Distances are computed in a vectorised batch using NumPy
#   broadcasting to avoid Python-level loops over training samples.
# =============================================================


class KNNClassifier:
    def __init__(self, k=5):
        """
        Parameters
        ----------
        k : int
            Number of nearest neighbours to consider.
        """
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        'Train' the model by memorising the training data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)
        """
        # Step 1: Store training data (no actual learning happens)
        self.X_train = np.array(X, dtype=np.float64)
        self.y_train = np.array(y)

    def _euclidean_distances(self, x):
        """
        Compute Euclidean distances from a single point x to all
        training samples using the identity:

            ||x - xᵢ||² = ||x||² + ||xᵢ||² - 2·xᵢ·x

        Vectorised with NumPy — no Python loop over training rows.

        Returns
        -------
        distances : ndarray, shape (n_train,)
        """
        # Squared differences summed over features
        diff = self.X_train - x          # broadcast: (n_train, n_features)
        return np.sqrt((diff ** 2).sum(axis=1))

    def predict(self, X):
        """
        Predict class labels for every sample in X.

        For each sample:
          - Compute distances to all training points.
          - Sort and take the K smallest-distance indices.
          - Majority-vote their labels.

        Returns
        -------
        predictions : ndarray, shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        predictions = []

        for x in X:
            # Step 2: Find distances to all training samples
            distances = self._euclidean_distances(x)

            # Step 3: Get indices of K nearest neighbours (ascending order)
            k_indices = np.argsort(distances)[:self.k]

            # Step 4: Retrieve their labels
            k_labels = self.y_train[k_indices]

            # Step 5: Majority vote — pick the most common label
            most_common = Counter(k_labels).most_common(1)[0][0]
            predictions.append(most_common)

        return np.array(predictions)


# ------------------------------------------------------------------
# Public API used by main.py
# ------------------------------------------------------------------

def train(X_train, y_train):
    """Train and return a KNNClassifier."""
    model = KNNClassifier(k=5)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Print accuracy and return it."""
    y_test = np.array(y_test)
    predictions = model.predict(X_test)
    acc = np.mean(predictions == y_test)
    print(f"KNN Accuracy: {acc:.4f}")
    return acc
