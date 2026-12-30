from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
ASSETS_DIR = Path("assets")


def load_and_prepare_data(url: str = DATA_URL) -> tuple[pd.DataFrame, pd.Series]:
    """Carrega a base de transações e aplica pré-processamento na coluna Amount."""
    df = pd.read_csv(url)
    print("Distribuição das classes:")
    print(df["Class"].value_counts(normalize=True))

    df["Amount_log"] = np.log1p(df["Amount"])
    scaler = StandardScaler()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y


def plot_evaluation_curves(y_test: pd.Series, y_probs: np.ndarray) -> None:
    """Gera e salva as curvas ROC e Precision-Recall em assets/."""
    ASSETS_DIR.mkdir(exist_ok=True)

    fpr, tpr, _ = roc_curve(y_test, y_probs)
    auc_score = roc_auc_score(y_test, y_probs)
    print(f"AUC (Logistic Regression): {auc_score:.4f}")

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
    plt.title("ROC Curve - Logistic Regression")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.savefig(ASSETS_DIR / "roc_curve.png", bbox_inches="tight")
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, y_probs)
    plt.figure()
    plt.plot(recall, precision)
    plt.title("Precision-Recall Curve - Logistic Regression")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.savefig(ASSETS_DIR / "precision_recall_curve.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    X, y = load_and_prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.3, random_state=42
    )

    # 1. Regressão Logística (Baseline)
    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train, y_train)
    y_pred = log_reg.predict(X_test)
    print("\n--- Regressão Logística (Baseline) ---")
    print(classification_report(y_test, y_pred))

    y_probs = log_reg.predict_proba(X_test)[:, 1]
    plot_evaluation_curves(y_test, y_probs)

    # 2. Random Forest com balanceamento de classes
    rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    print("\n--- Random Forest ---")
    print(classification_report(y_test, rf.predict(X_test)))

    # 3. Pipeline + Regressão Logística com limiar customizado
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)
    y_probs_pipe = pipeline.predict_proba(X_test)[:, 1]
    threshold = 0.3
    y_pred_custom = (y_probs_pipe > threshold).astype(int)
    print(f"\n--- Pipeline + Regressão Logística (Limiar {threshold}) ---")
    print(classification_report(y_test, y_pred_custom))

    # 4. XGBoost
    xgb = XGBClassifier(
        scale_pos_weight=10,
        eval_metric="logloss",
        random_state=42,
    )
    xgb.fit(X_train, y_train)
    print("\n--- XGBoost ---")
    print(classification_report(y_test, xgb.predict(X_test)))


if __name__ == "__main__":
    main()
