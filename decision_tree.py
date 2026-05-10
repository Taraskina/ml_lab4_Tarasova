import numpy as np
from collections import Counter

class DecisionTreeNode:
    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None, proba=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.proba = proba

class CustomDecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.n_classes = None
        if random_state is not None:
            np.random.seed(random_state)

    def _gini(self, y):
        if len(y) == 0: return 0
        counts = np.bincount(y, minlength=self.n_classes)
        p = counts / len(y)
        return 1 - np.sum(p ** 2)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split: return None, None, None, None

        best_gini = self._gini(y)
        best_idx = best_thr = None
        best_left_mask = best_right_mask = None

        if best_gini == 0: return None, None, None, None

        for idx in range(n_features):
            values = np.unique(X[:, idx])
            # ограничиваем число порогов до 20 для скорости
            if len(values) > 20:
                thresholds = np.percentile(values, np.linspace(0, 100, 20))
            else:
                thresholds = (values[:-1] + values[1:]) / 2

            for thr in thresholds:
                left_mask = X[:, idx] <= thr
                right_mask = ~left_mask
                if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
                    continue

                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (left_mask.sum() * gini_left + right_mask.sum() * gini_right) / n_samples

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_idx = idx
                    best_thr = thr
                    best_left_mask = left_mask
                    best_right_mask = right_mask

        return best_idx, best_thr, best_left_mask, best_right_mask

    def _build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if (self.max_depth and depth >= self.max_depth) or n_labels == 1 or n_samples < self.min_samples_split:
            counter = Counter(y)
            most_common = counter.most_common(1)[0][0]
            proba = np.array([counter.get(c, 0)/n_samples for c in range(self.n_classes)])
            return DecisionTreeNode(value=most_common, proba=proba)

        idx, thr, left_mask, right_mask = self._best_split(X, y)
        if idx is None:
            counter = Counter(y)
            most_common = counter.most_common(1)[0][0]
            proba = np.array([counter.get(c, 0)/n_samples for c in range(self.n_classes)])
            return DecisionTreeNode(value=most_common, proba=proba)

        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_node = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return DecisionTreeNode(feature_idx=idx, threshold=thr, left=left_node, right=right_node)

    def fit(self, X, y):
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.int32)
        self.n_classes = len(np.unique(y))
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _predict_one(self, x, node):
        if node.value is not None: return node.value
        if x[node.feature_idx] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

    def predict(self, X):
        X = np.array(X, dtype=np.float64)
        return np.array([self._predict_one(x, self.root) for x in X])

    def _predict_proba_one(self, x, node):
        if node.proba is not None: return node.proba
        if x[node.feature_idx] <= node.threshold:
            return self._predict_proba_one(x, node.left)
        else:
            return self._predict_proba_one(x, node.right)

    def predict_proba(self, X):
        X = np.array(X, dtype=np.float64)
        return np.array([self._predict_proba_one(x, self.root) for x in X])
