# random_forest_fast_stable.py
import numpy as np
from decision_tree import CustomDecisionTreeClassifier
from sklearn.utils import resample

class CustomRandomForestClassifier:
    def __init__(
        self,
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features=None,
        bootstrap=False,              # ← фикс
        random_state=42
    ):

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.trees = []
        self.feature_indices = []

    def _get_random_features(self, n_features, rng):
        if self.max_features == "sqrt":
            n = max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            n = max(1, int(np.log2(n_features)))
        else:
            n = n_features
        return rng.choice(n_features, n, replace=False)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples, n_features = X.shape

        self.trees = []
        self.feature_indices = []

        rng_main = np.random.RandomState(self.random_state)

        for i in range(self.n_estimators):
            rng = np.random.RandomState(rng_main.randint(0, 1_000_000))

            # Bootstrap
            if self.bootstrap:
                idx = rng.randint(0, n_samples, size=n_samples)  # ← фикс
            else:
                idx = np.arange(n_samples)

            X_boot = X[idx]
            y_boot = y[idx]

            # Случайные признаки
            feat_idx = self._get_random_features(n_features, rng)
            X_sub = X_boot[:, feat_idx]

            tree = CustomDecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=rng.randint(0, 1_000_000)
            )
            tree.fit(X_sub, y_boot)

            self.trees.append(tree)
            self.feature_indices.append(feat_idx)

        return self

    def predict(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]

        all_probas = np.zeros((self.n_estimators, n_samples), dtype=np.float64)

        for i, tree in enumerate(self.trees):
            feat_idx = self.feature_indices[i]
            proba = tree.predict_proba(X[:, feat_idx])[:, 1]  # вероятность класса 1
            all_probas[i] = proba

        proba_class_1 = all_probas.mean(axis=0)
        return (proba_class_1 >= 0.5).astype(int)

    def predict_proba(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]

        all_probas = np.zeros((self.n_estimators, n_samples), dtype=np.float64)

        for i, tree in enumerate(self.trees):
            feat_idx = self.feature_indices[i]
            proba = tree.predict_proba(X[:, feat_idx])[:, 1]
            all_probas[i] = proba

        proba_class_1 = all_probas.mean(axis=0)
        proba_class_0 = 1 - proba_class_1

        return np.stack([proba_class_0, proba_class_1], axis=1)

