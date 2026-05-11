import numpy as np
from collections import Counter

class Node:
    """A single node in the decision tree."""
    def __init__(self, feature=None, threshold=None,
                 left=None, right=None, value=None):
        self.feature   = feature   
        self.threshold = threshold 
        self.left      = left      
        self.right     = right     
        self.value     = value     

    @property
    def is_leaf(self):
        return self.value is not None

class DecisionTreeClassifier:
    def __init__(self, max_depth=10, min_samples_split=2,
                 max_features=None, random_state=42):
        """
        Parameters
        ----------
        max_depth        : int        – maximum tree depth.
        min_samples_split: int        – minimum samples needed to split.
        max_features     : int | None – features sampled per split.
                                        None means all features.
                                        'sqrt' or an integer both work.
        random_state     : int        – seed for reproducibility.
        """
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.max_features      = max_features
        self.rng               = np.random.default_rng(seed=random_state)
        self.root              = None

    # ----------------------------------------------------------
    # Impurity & Information Gain
    # ----------------------------------------------------------

    @staticmethod
    def _gini(y):
        """
        Gini Impurity = 1 - Σ p_c²
        Pure node → 0.  Evenly split binary node → 0.5.
        """
        if len(y) == 0:
            return 0.0
        counts = Counter(y)
        n = len(y)
        return 1.0 - sum((c / n) ** 2 for c in counts.values())

    def _information_gain(self, parent_y, left_y, right_y):
        """
        IG = Gini(parent) - weighted average Gini of children.
        Children are weighted by their fraction of parent samples.
        """
        n = len(parent_y)
        if n == 0:
            return 0.0
        w_l = len(left_y)  / n
        w_r = len(right_y) / n
        return (self._gini(parent_y)
                - w_l * self._gini(left_y)
                - w_r * self._gini(right_y))

    # ----------------------------------------------------------
    # Split helpers
    # ----------------------------------------------------------

    @staticmethod
    def _split(X, y, feature, threshold):
        """Partition into left (≤ threshold) and right (> threshold)."""
        mask = X[:, feature] <= threshold
        return X[mask], y[mask], X[~mask], y[~mask]

    def _best_split(self, X, y, n_features_total):
        """
        Find the split that maximises Information Gain.

        Randomly samples `self.max_features` candidate features instead
        of checking all features — reduces O(n_features) to O(sqrt(n_f)).
        """
        # Determine how many features to sample
        k = self.max_features if self.max_features else n_features_total
        k = min(k, n_features_total)

        # Randomly choose k feature indices (without replacement)
        feat_indices = self.rng.choice(n_features_total, size=k, replace=False)

        best_ig, best_feat, best_thresh = -1.0, None, None

        for feat in feat_indices:
            col = X[:, feat]
            values = np.unique(col)
            if len(values) < 2:
                continue
            # Midpoints between consecutive unique values as thresholds
            thresholds = (values[:-1] + values[1:]) / 2.0

            for thresh in thresholds:
                mask = col <= thresh
                y_left, y_right = y[mask], y[~mask]
                ig = self._information_gain(y, y_left, y_right)
                if ig > best_ig:
                    best_ig, best_feat, best_thresh = ig, feat, thresh

        return best_feat, best_thresh

    # ----------------------------------------------------------
    # Recursive tree builder
    # ----------------------------------------------------------

    def _build(self, X, y, depth):
        """
        Recursively build the tree.

        Base cases (create a leaf):
          • depth limit reached
          • too few samples to split
          • node is already pure
        """
        n_samples    = len(y)
        n_classes    = len(np.unique(y))
        n_feat_total = X.shape[1]

        # --- Base cases → leaf node ---
        if (depth >= self.max_depth
                or n_samples < self.min_samples_split
                or n_classes == 1):
            leaf_val = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_val)

        # --- Find best split ---
        feat, thresh = self._best_split(X, y, n_feat_total)

        if feat is None:                      # no informative split found
            leaf_val = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_val)

        # --- Partition and recurse ---
        X_l, y_l, X_r, y_r = self._split(X, y, feat, thresh)

        left_child  = self._build(X_l, y_l, depth + 1)
        right_child = self._build(X_r, y_r, depth + 1)

        return Node(feature=feat, threshold=thresh,
                    left=left_child, right=right_child)

    # ----------------------------------------------------------
    # Public interface
    # ----------------------------------------------------------

    def fit(self, X, y):
        """Build the decision tree from training data."""
        X = np.array(X, dtype=np.float64)
        y = np.array(y)
        self.root = self._build(X, y, depth=0)

    def _predict_one(self, x, node):
        """Traverse the tree for a single sample."""
        if node.is_leaf:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        """
        Predict class labels for all samples in X.

        Returns
        -------
        predictions : ndarray, shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        return np.array([self._predict_one(x, self.root) for x in X])


# ------------------------------------------------------------------
# Public API used by main.py
# ------------------------------------------------------------------

def train(X_train, y_train):
    """
    Train and return a DecisionTreeClassifier.

    max_features = sqrt(n_features) keeps training fast on
    high-dimensional TF-IDF vectors (3000 features).
    """
    n_features = X_train.shape[1]
    max_feat = max(1, int(np.sqrt(n_features)))
    model = DecisionTreeClassifier(max_depth=10,
                                   min_samples_split=2,
                                   max_features=max_feat)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Print accuracy and return it."""
    y_test = np.array(y_test)
    predictions = model.predict(X_test)
    acc = np.mean(predictions == y_test)
    print(f"Decision Tree Accuracy: {acc:.4f}")
    return acc
