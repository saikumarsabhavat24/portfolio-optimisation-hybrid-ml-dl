"""Two classifiers and a common set of classification metrics."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def train_trees(x, y):
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=6,
                                                min_samples_leaf=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=60, max_depth=2,
                                                        learning_rate=0.05, random_state=42),
    }
    for model in models.values():
        model.fit(x, y)
    return models


def evaluate_predictions(actual, probabilities):
    rows = []
    for name in probabilities:
        p = probabilities[name]
        predicted = (p >= 0.5).astype(int)
        accuracy = accuracy_score(actual, predicted)
        auc = np.nan
        if len(np.unique(actual)) == 2:
            auc = roc_auc_score(actual, p)
        rows.append([name, accuracy,
                     precision_score(actual, predicted, zero_division=0),
                     recall_score(actual, predicted, zero_division=0),
                     f1_score(actual, predicted, zero_division=0),
                     1 - accuracy, np.mean((actual - p) ** 2), auc])
    columns = ["Model", "Accuracy", "Precision", "Recall", "F1",
               "Error rate", "Brier error", "ROC-AUC"]
    return pd.DataFrame(rows, columns=columns).set_index("Model")
