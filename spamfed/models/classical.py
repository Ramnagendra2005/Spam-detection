from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


def _maybe_smote(X_train, y_train, random_state: int):
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        return X_train, y_train

    # SMOTE does not support sparse matrices in all settings, so convert to dense.
    X_dense = X_train.toarray() if hasattr(X_train, "toarray") else np.asarray(X_train)
    smote = SMOTE(random_state=random_state)
    X_balanced, y_balanced = smote.fit_resample(X_dense, y_train)
    return X_balanced, y_balanced


def train_logistic_regression(
    X_train,
    y_train,
    use_class_weights: bool,
    use_smote: bool,
    random_state: int,
) -> LogisticRegression:
    X_fit, y_fit = X_train, y_train
    if use_smote:
        X_fit, y_fit = _maybe_smote(X_train, y_train, random_state)

    class_weight: Optional[str] = "balanced" if use_class_weights else None
    model = LogisticRegression(
        max_iter=300,
        solver="liblinear",
        class_weight=class_weight,
        random_state=random_state,
    )
    model.fit(X_fit, y_fit)
    return model


def train_naive_bayes(X_train, y_train) -> MultinomialNB:
    model = MultinomialNB(alpha=1.0)
    model.fit(X_train, y_train)
    return model
