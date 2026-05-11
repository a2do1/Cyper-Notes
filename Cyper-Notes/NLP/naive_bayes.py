import numpy as np


# =============================================================
# Naive Bayes Classifier – implemented from scratch
# =============================================================
# Theory:
#   P(class | x) ∝ P(class) * ∏ P(x_i | class)
#
# For numerical / TF-IDF features we use a Gaussian distribution
# to model each feature per class (Gaussian Naive Bayes):
#   P(x_i | class) = (1 / sqrt(2π σ²)) * exp(-(x_i - μ)² / (2σ²))
#
# Steps:
#   1. Separate training samples by class.
#   2. Compute prior: P(class) = count(class) / total_samples
#   3. Compute per-class, per-feature mean and variance.
#   4. At prediction time, compute log-posterior for each class and
#      pick the class with the highest value.
# =============================================================


class NaiveBayesClassifier:
    def fit(self, X, y):
        """
        Train the classifier.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)
        """
        X = np.array(X)
        y = np.array(y)

        self.classes_ = np.unique(y)          # e.g. [0, 1]
        n_samples, n_features = X.shape

        # --- Step 1: Compute class priors (in log space) ---
        # P(class) = number of samples in class / total samples
        self.log_priors_ = {}
        for c in self.classes_:
            count_c = np.sum(y == c)
            self.log_priors_[c] = np.log(count_c / n_samples)

        # --- Step 2: Compute per-class Gaussian parameters ---
        # For each class and each feature, store the mean and variance
        self.means_ = {}      # class -> array of shape (n_features,)
        self.variances_ = {}  # class -> array of shape (n_features,)

        for c in self.classes_:
            X_c = X[y == c]                    # rows belonging to class c
            self.means_[c] = X_c.mean(axis=0)
            # Add small epsilon (var_smoothing) to avoid zero variance
            self.variances_[c] = X_c.var(axis=0) + 1e-9

    def _log_likelihood(self, x, c):
        """
        Compute log P(x | class=c) summed over all features.

        Assumes features are conditionally independent (Naive assumption).
        Uses Gaussian PDF in log space to avoid numerical underflow:
            log P(x_i | c) = -0.5 * log(2π σ²) - (x_i - μ)² / (2σ²)
        """
        mu = self.means_[c]
        var = self.variances_[c]

        log_prob = -0.5 * np.log(2 * np.pi * var) \
                   - ((x - mu) ** 2) / (2 * var)
        return log_prob.sum()

    def predict(self, X):
        """
        Predict class labels for samples in X.

        For each sample, compute the log-posterior for every class:
            log P(c | x) ∝ log P(c) + Σ log P(x_i | c)
        Then select the class with the highest score.

        Returns
        -------
        predictions : ndarray, shape (n_samples,)
        """
        X = np.array(X)
        predictions = []
        for x in X:
            scores = {
                c: self.log_priors_[c] + self._log_likelihood(x, c)
                for c in self.classes_
            }
            predictions.append(max(scores, key=scores.get))
        return np.array(predictions)


# ------------------------------------------------------------------
# Public API used by main.py
# ------------------------------------------------------------------

def train(X_train, y_train):
    """Train and return a NaiveBayesClassifier."""
    model = NaiveBayesClassifier()
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Print accuracy and return it."""
    y_test = np.array(y_test)
    predictions = model.predict(X_test)
    acc = np.mean(predictions == y_test)
    print(f"Naive Bayes Accuracy: {acc:.4f}")
    return acc
