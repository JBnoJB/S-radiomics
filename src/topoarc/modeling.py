from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class FoldResult:
    fold_index: int
    accuracy: float
    auc: float


def load_feature_table(csv_path: str | Path, id_col: str = "ID", target_col: str = "PCR") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    data = pd.read_csv(csv_path).dropna()
    x = data.drop([id_col, target_col], axis=1)
    y = data[target_col].to_numpy()
    return data, x, y


def run_five_fold_cv(
    train_csv: str | Path,
    output_model: str | Path = "best_model.joblib",
    output_csv: str | Path = "five_fold_results.csv",
    target_col: str = "PCR",
    id_col: str = "ID",
    random_state: int = 42,
) -> list[FoldResult]:
    _, x, y = load_feature_table(train_csv, id_col=id_col, target_col=target_col)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x.to_numpy())
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    results: list[FoldResult] = []
    models: list[SVC] = []

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(x_scaled, y), start=1):
        x_train = x_scaled[train_idx]
        x_test = x_scaled[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        model = SVC(kernel="rbf", probability=True, random_state=random_state)
        model.fit(x_train, y_train)

        pred = model.predict(x_test)
        prob = model.predict_proba(x_test)[:, 1]
        accuracy = accuracy_score(y_test, pred)
        auc = roc_auc_score(y_test, prob)

        results.append(FoldResult(fold_index=fold_index, accuracy=accuracy, auc=auc))
        models.append(model)

    pd.DataFrame([result.__dict__ for result in results]).to_csv(output_csv, index=False)
    dump(models[0], output_model)
    return results

