from __future__ import annotations

import argparse
import logging
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

log = logging.getLogger("benchmark")

RANDOM_STATE = 42
N_FOLDS = 5
TEST_SIZE = 0.2
SMOTE_K = 3          # Azınlık sınıfı küçük olduğu için varsayılan (5) yerine 3
PASS_MARK = 10
ENSEMBLE_NAME = "Soft Voting (XGB+RF+SVM)"
ENSEMBLE_MEMBERS = ("XGBoost", "Random Forest", "SVM")

CV_METRICS = {
    "ROC-AUC": "roc_auc",
    "PR-AUC": "average_precision",
    "Kesinlik": "precision",
    "Duyarlılık": "recall",
    "F1": "f1",
}

CLASS_NAMES = {
    "student": ("Kaldı", "Geçti"),
    "mental_health": ("Depresyon yok", "Depresyon"),
}

# Veri yükleme
def add_student_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["Family_Edu"] = X["Medu"] + X["Fedu"]
    X["Total_Alc"] = X["Dalc"] + 2 * X["Walc"]
    X["Failures_Log"] = np.log1p(X["failures"])
    return X


def load_student_performance() -> tuple[pd.DataFrame, pd.Series]:
    """G1 ve G2 dönem notları, G3 ile neredeyse aynı bilgiyi taşıdığı için sızıntı olarak çıkarılır."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=320)
    X = dataset.data.features.drop(columns=["G1", "G2"])
    y = (dataset.data.targets["G3"] >= PASS_MARK).astype(int)
    return add_student_features(X), y


def load_mental_health(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {path}. CSV dosyasını belirtilen yola koyun "
            "veya --data ile doğru yolu verin."
        )
    df = pd.read_csv(path)
    y = df.pop("depression_label").astype(int)
    return df, y

# Ön işleme
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),  # Aykırı değerlere karşı dayanıklı
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])


def build_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=100, eval_metric="logloss", random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=9, weights="distance"),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
    }
    members = [(name, models[name]) for name in ENSEMBLE_MEMBERS]
    models[ENSEMBLE_NAME] = VotingClassifier(members, voting="soft")
    return models


# Hold-out aşamasında GridSearch uygulanan modeller ve parametre ızgaraları
TUNING_GRIDS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        {"C": [0.01, 0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"n_estimators": [100, 300], "max_depth": [3, 5, None], "min_samples_leaf": [1, 5]},
    ),
    "XGBoost": (
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
        {"n_estimators": [100, 200], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1]},
    ),
    "SVM": (
        SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]},
    ),
}


def make_pipeline(preprocessor: ColumnTransformer, clf) -> Pipeline:
    """Ön işleme ve SMOTE yalnızca eğitim katlarında çalışır; değerlendirme verisine sızmaz."""
    return Pipeline([
        ("prep", clone(preprocessor)),
        ("smote", SMOTE(k_neighbors=SMOTE_K, random_state=RANDOM_STATE)),
        ("clf", clone(clf)),
    ])


# Değerlendirme
def youden_threshold(y_true, scores) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    return float(thresholds[np.argmax(tpr - fpr)])


def select_threshold(model, X, y, cv) -> float:
    """Eşik yalnızca eğitim verisinin out-of-fold tahminlerinden seçilir."""
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    return youden_threshold(y, oof)


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
        "Eşik": threshold,
        "Doğruluk": (tp + tn) / (tp + tn + fp + fn),
        "Kesinlik": precision_score(y_true, y_pred, zero_division=0),
        "Duyarlılık": recall_score(y_true, y_pred, zero_division=0),
        "Özgüllük": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def cross_validation_table(X, y, preprocessor, cv) -> pd.DataFrame:
    rows = []
    for name, clf in build_models().items():
        log.info("CV: %s", name)
        res = cross_validate(make_pipeline(preprocessor, clf), X, y, cv=cv,
                             scoring=CV_METRICS, n_jobs=-1)
        row = {"Model": name}
        for label in CV_METRICS:
            values = res[f"test_{label}"]
            row[label] = values.mean()
            row[f"{label} (std)"] = values.std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)


def holdout_evaluation(X, y, preprocessor, cv):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 1) Seçili modeller için GridSearch (yalnızca eğitim verisi)
    fitted = {}
    for name, (clf, grid) in TUNING_GRIDS.items():
        log.info("GridSearch: %s", name)
        search = GridSearchCV(
            make_pipeline(preprocessor, clf),
            {f"clf__{k}": v for k, v in grid.items()},
            cv=cv, scoring="average_precision", n_jobs=-1,
        )
        search.fit(X_tr, y_tr)
        fitted[name] = search.best_estimator_
        log.info("%s en iyi parametreler: %s", name, search.best_params_)

    # 2) Diğer modeller varsayılan parametrelerle
    for name, clf in build_models().items():
        if name in fitted or name == ENSEMBLE_NAME:
            continue
        fitted[name] = make_pipeline(preprocessor, clf).fit(X_tr, y_tr)

    # 3) Topluluk: ayarlanmış üç modelin soft voting'i
    members = [(n, fitted[n]) for n in ENSEMBLE_MEMBERS]
    fitted[ENSEMBLE_NAME] = VotingClassifier(members, voting="soft").fit(X_tr, y_tr)

    # 4) Değerlendirme: eşik eğitimden, metrikler test setinden
    rows, scores_map, thresholds = [], {}, {}
    for name, model in fitted.items():
        thr = select_threshold(model, X_tr, y_tr, cv)
        scores = model.predict_proba(X_te)[:, 1]
        rows.append({"Model": name, **threshold_metrics(y_te, scores, thr)})
        scores_map[name] = scores
        thresholds[name] = thr

    results = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
    return results, y_te, scores_map, thresholds


# Grafikler
def plot_curves(y_true, scores_map, path: Path):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(16, 7))
    for name, scores in scores_map.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax_roc.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_true, scores):.2f})")
        ax_pr.plot(recall, precision, label=f"{name} ({average_precision_score(y_true, scores):.2f})")

    base_rate = float(np.mean(y_true))
    ax_roc.plot([0, 1], [0, 1], "k--", label="Rastgele")
    ax_pr.axhline(base_rate, color="k", linestyle="--", label=f"Taban oran ({base_rate:.2f})")
    ax_roc.set(title="ROC Eğrileri (hold-out test)", xlabel="Yanlış Pozitif Oranı",
               ylabel="Doğru Pozitif Oranı")
    ax_pr.set(title="Precision-Recall Eğrileri (hold-out test)", xlabel="Duyarlılık (Recall)",
              ylabel="Kesinlik (Precision)")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions(y_true, scores_map, thresholds, class_names, path: Path):
    n = len(scores_map)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, scores) in zip(axes, scores_map.items()):
        y_pred = (scores >= thresholds[name]).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nEşik = {thresholds[name]:.2f}", fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Çalıştırma
def run(key: str, X: pd.DataFrame, y: pd.Series, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    log.info("Veri: %d örnek, %d özellik, pozitif=%d (%.1f%%)",
             len(y), X.shape[1], n_pos, 100 * y.mean())
    if min(n_pos, n_neg) < 50:
        log.warning("Azınlık sınıfında az örnek var; metrikler yüksek varyans taşıyabilir.")

    preprocessor = build_preprocessor(X)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_table = cross_validation_table(X, y, preprocessor, cv)
    cv_table.to_csv(out_dir / "cross_validation.csv", index=False)

    holdout, y_te, scores_map, thresholds = holdout_evaluation(X, y, preprocessor, cv)
    holdout.to_csv(out_dir / "holdout_test.csv", index=False)
    plot_curves(y_te, scores_map, out_dir / "roc_pr_curves.png")
    plot_confusions(y_te, scores_map, thresholds, CLASS_NAMES[key], out_dir / "confusion_matrices.png")

    print(f"\n{'Çapraz doğrulama (5 katlı, ortalama)':^80}")
    print(cv_table[[c for c in cv_table.columns if "(std)" not in c]].round(3).to_string(index=False))
    print(f"\n{'Hold-out test sonuçları':^80}")
    print(holdout.round(3).to_string(index=False))
    log.info("Çıktılar kaydedildi: %s", out_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tablo verisi üzerinde sınıflandırıcı karşılaştırması.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Çıktı klasörü")
    sub = parser.add_subparsers(dest="task", required=True)
    sub.add_parser("student", help="UCI öğrenci performansı (G3 >= 10 -> geçti)")
    mh = sub.add_parser("mental-health", help="Ergen ruh sağlığı veri seti (depression_label)")
    mh.add_argument("--data", type=Path, required=True, help="Teen_Mental_Health_Dataset.csv yolu")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    # SVC(probability=True) için sürüme bağlı kütüphane uyarılarını gizle
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    args = parse_args()

    if args.task == "student":
        key = "student"
        X, y = load_student_performance()
    else:
        key = "mental_health"
        X, y = load_mental_health(args.data)

    run(key, X, y, args.out / key)


if __name__ == "__main__":
    main()
