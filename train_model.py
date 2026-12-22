"""
train_model.py
==============
Entrenamiento de múltiples modelos de clasificación y regresión.
Guarda pipelines + datos de análisis pre-computados para Streamlit.

Orden de ejecución:
    1. python import_to_mysql.py
    2. python train_model.py        ← solo una vez (o cuando quieras reentrenar)
    3. streamlit run app.py

Artefactos generados en /artifacts:
    clf_<Modelo>.joblib             pipeline completo por clasificador
    reg_<Modelo>.joblib             pipeline completo por regresor
    analysis_data.joblib            curvas, ROC, CM, métricas (para Streamlit)
    model_metadata.json             resumen legible, mejores modelos
"""

import json, os, warnings, time
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, learning_curve
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve, auc,
    confusion_matrix, accuracy_score, f1_score,
    mean_absolute_error, r2_score, mean_squared_error,
)
import joblib

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

load_dotenv()

# Path siempre relativo al script, sin importar desde dónde lo corras
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

DB_CONFIG = {
    "user":     os.getenv("MYSQL_USER", "root"),
    "password": quote_plus(os.getenv("MYSQL_PASSWORD", "")),  # se lee del archivo .env
    "host":     "localhost",
    "port":     "3306",
    "db":       "credit",
}

EDU_ORDER = ["Bas", "Med", "SupInc", "SupCom", "Posg"]
CAT_COLS  = ["Education"]
NUM_COLS  = [
    "Age", "Employ", "Address", "Income",
    "Leverage", "Creddebt", "OthDebt",
    "MonthlyLoad", "OthDebtRatio",
]

# ══════════════════════════════════════════════════════════════════════════════
# DICCIONARIO DE MODELOS
# Para añadir un nuevo modelo: agrega una entrada aquí, nada más cambia.
# ══════════════════════════════════════════════════════════════════════════════

CLASSIFIERS = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "params": {
            "clf__C":      [0.01, 0.1, 1, 10],
            "clf__solver": ["liblinear", "lbfgs"],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "params": {
            "clf__n_estimators":      [100, 200],
            "clf__max_depth":         [None, 10, 20],
            "clf__min_samples_split": [2, 5],
        },
    },
    "Gradient Boosting": {
        "model": GradientBoostingClassifier(random_state=42),
        "params": {
            "clf__n_estimators":  [100, 200],
            "clf__max_depth":     [3, 5],
            "clf__learning_rate": [0.05, 0.1],
        },
    },
}

REGRESSORS = {
    "Ridge": {
        "model": Ridge(),
        "params": {"reg__alpha": [0.1, 1, 10, 100]},
    },
    "Random Forest": {
        "model": RandomForestRegressor(random_state=42, n_jobs=-1),
        "params": {
            "reg__n_estimators": [100, 200],
            "reg__max_depth":    [None, 10, 20],
        },
    },
    "Gradient Boosting": {
        "model": GradientBoostingRegressor(random_state=42),
        "params": {
            "reg__n_estimators":  [100, 200],
            "reg__max_depth":     [3, 5],
            "reg__learning_rate": [0.05, 0.1],
        },
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# CARGA Y PREPROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def load_data(engine) -> pd.DataFrame:
    print("📥 Cargando datos de MySQL...")
    chunks = []
    for chunk in pd.read_sql("SELECT * FROM bankloan_data", con=engine, chunksize=10_000):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    print(f"   → {len(df):,} registros cargados")
    return df


def load_data_from_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"📥 CSV cargado: {len(df):,} registros")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    if "OthDebtRatio" not in df.columns:
        df["OthDebtRatio"] = df["OthDebt"] / (df["Income"] + 1e-9)

    if "AssignedCredit" not in df.columns:
        edu_map = {"Bas": 1, "Med": 2, "SupInc": 2.5, "SupCom": 2.8, "Posg": 3}
        df["AssignedCredit"] = df.apply(
            lambda r: round(
                r["Income"]
                * (1 + edu_map.get(r["Education"], 1) * 0.12)
                * (1 + (r["Age"] - 30) / 100)
                * (1 - min(0.5, r.get("OthDebtRatio", 0))),
                0,
            ),
            axis=1,
        )

    df["Education"] = df["Education"].str.strip()
    df.drop_duplicates(subset="customer", keep="first", inplace=True)
    df.dropna(subset=CAT_COLS + NUM_COLS + ["Default", "AssignedCredit"], inplace=True)
    for col in NUM_COLS:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    print(f"   → Después de limpieza: {len(df):,} registros")
    return df

# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSOR COMPARTIDO
# ══════════════════════════════════════════════════════════════════════════════

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    categories=[EDU_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                CAT_COLS,
            ),
            ("num", StandardScaler(), NUM_COLS),
        ],
        remainder="drop",
    )

# ══════════════════════════════════════════════════════════════════════════════
# ENTRENAMIENTO GENÉRICO
# ══════════════════════════════════════════════════════════════════════════════

def train_single(name, model_cfg, step_name, X_train, y_train, cv, scoring):
    """Construye pipeline → GridSearchCV → retorna mejor pipeline."""
    print(f"   ▸ {name}...", end=" ", flush=True)
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        (step_name, model_cfg["model"]),
    ])
    grid = GridSearchCV(pipe, model_cfg["params"], cv=cv, scoring=scoring, n_jobs=-1)
    t0 = time.time()
    grid.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 2)
    print(f"✓  {elapsed}s | cv_score={grid.best_score_:.4f} | {grid.best_params_}")
    return grid.best_estimator_, grid.best_params_, round(grid.best_score_, 4), elapsed

# ══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS POST-ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

def _learning_curve_data(pipe, X, y, cv, scoring):
    ts, tr, vs = learning_curve(
        pipe, X, y, cv=cv, scoring=scoring,
        train_sizes=np.linspace(0.1, 1.0, 8),
        n_jobs=-1, shuffle=True, random_state=42,
    )
    return {
        "train_sizes": ts.tolist(),
        "train_mean":  np.mean(tr, axis=1).tolist(),
        "train_std":   np.std(tr,  axis=1).tolist(),
        "val_mean":    np.mean(vs, axis=1).tolist(),
        "val_std":     np.std(vs,  axis=1).tolist(),
    }


def _feature_importance(pipe, step_name):
    try:
        model = pipe.named_steps[step_name]
        feat_names = CAT_COLS + NUM_COLS
        if hasattr(model, "feature_importances_"):
            return dict(zip(feat_names, model.feature_importances_.tolist()))
        if hasattr(model, "coef_"):
            coef = model.coef_
            vals = np.abs(coef[0] if coef.ndim > 1 else coef).tolist()
            return dict(zip(feat_names, vals))
    except Exception:
        pass
    return None


def clf_analysis(pipe, X_train, y_train, X_test, y_test, cv, best_params, cv_score, t):
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    return {
        "best_params": best_params,
        "cv_score":    cv_score,
        "train_time":  t,
        "metrics": {
            "accuracy":   round(accuracy_score(y_test, y_pred), 4),
            "auc_roc":    round(roc_auc_score(y_test, y_proba), 4),
            "f1_macro":   round(f1_score(y_test, y_pred, average="macro"), 4),
            "f1_default": round(f1_score(y_test, y_pred, pos_label=1), 4),
            "report":     classification_report(
                y_test, y_pred,
                target_names=["No Default", "Default"],
                output_dict=True,
            ),
        },
        "confusion_matrix":   confusion_matrix(y_test, y_pred).tolist(),
        "roc":                {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(auc(fpr, tpr), 4)},
        "learning_curve":     _learning_curve_data(pipe, X_train, y_train, cv, "roc_auc"),
        "feature_importance": _feature_importance(pipe, "clf"),
    }


def reg_analysis(pipe, X_train, y_train, X_test, y_test, cv, best_params, cv_score, t):
    y_pred = pipe.predict(X_test)
    return {
        "best_params": best_params,
        "cv_score":    cv_score,
        "train_time":  t,
        "metrics": {
            "mae":  round(mean_absolute_error(y_test, y_pred), 2),
            "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
            "r2":   round(r2_score(y_test, y_pred), 4),
        },
        "y_true":             y_test.tolist(),
        "y_pred":             y_pred.tolist(),
        "residuals":          (np.array(y_test) - y_pred).tolist(),
        "learning_curve":     _learning_curve_data(pipe, X_train, y_train, cv, "r2"),
        "feature_importance": _feature_importance(pipe, "reg"),
    }

# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE COMPLETO
# ══════════════════════════════════════════════════════════════════════════════

def run_training(X, y_clf, y_reg):
    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_clf, y_reg,
        test_size=0.2, stratify=y_clf, random_state=42,
    )
    cv_clf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ── Clasificadores ────────────────────────────────────────────────────────
    print("\n🔵 CLASIFICADORES (Default)")
    print("─" * 55)
    clf_result  = {}
    clf_summary = []

    for name, cfg in CLASSIFIERS.items():
        pipe, bp, cv_sc, t = train_single(name, cfg, "clf", X_train, yc_train, cv_clf, "roc_auc")
        analysis = clf_analysis(pipe, X_train, yc_train, X_test, yc_test, cv_clf, bp, cv_sc, t)
        clf_result[name] = analysis
        clf_summary.append({
            "Modelo":     name,
            "AUC-ROC":    analysis["metrics"]["auc_roc"],
            "Accuracy":   analysis["metrics"]["accuracy"],
            "F1-Default": analysis["metrics"]["f1_default"],
            "F1-Macro":   analysis["metrics"]["f1_macro"],
            "CV AUC":     cv_sc,
            "Train (s)":  t,
        })
        joblib.dump(pipe, ARTIFACTS_DIR / f"clf_{name.replace(' ', '_')}.joblib")

    # ── Regresores ────────────────────────────────────────────────────────────
    print("\n🟢 REGRESORES (AssignedCredit)")
    print("─" * 55)
    reg_result  = {}
    reg_summary = []

    for name, cfg in REGRESSORS.items():
        pipe, bp, cv_sc, t = train_single(name, cfg, "reg", X_train, yr_train, 5, "r2")
        analysis = reg_analysis(pipe, X_train, yr_train, X_test, yr_test, 5, bp, cv_sc, t)
        reg_result[name] = analysis
        reg_summary.append({
            "Modelo":    name,
            "R²":        analysis["metrics"]["r2"],
            "MAE":       analysis["metrics"]["mae"],
            "RMSE":      analysis["metrics"]["rmse"],
            "CV R²":     cv_sc,
            "Train (s)": t,
        })
        joblib.dump(pipe, ARTIFACTS_DIR / f"reg_{name.replace(' ', '_')}.joblib")

    # ── Guardar análisis ──────────────────────────────────────────────────────
    joblib.dump(
        {
            "classifiers": clf_result,
            "regressors":  reg_result,
            "clf_summary": clf_summary,
            "reg_summary": reg_summary,
            "feature_cols": CAT_COLS + NUM_COLS,
        },
        ARTIFACTS_DIR / "analysis_data.joblib",
    )

    best_clf = max(clf_summary, key=lambda x: x["AUC-ROC"])["Modelo"]
    best_reg = max(reg_summary, key=lambda x: x["R²"])["Modelo"]

    meta = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "best_clf":   best_clf,
        "best_reg":   best_reg,
        "cat_cols":   CAT_COLS,
        "num_cols":   NUM_COLS,
        "edu_order":  EDU_ORDER,
        "clf_names":  list(CLASSIFIERS.keys()),
        "reg_names":  list(REGRESSORS.keys()),
        "n_train":    len(X_train),
        "n_test":     len(X_test),
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # ── Snapshot del dataframe para EDA (Streamlit Cloud no tiene MySQL) ──────
    # Guardamos una copia del dataframe limpio para que el módulo EDA
    # lo cargue desde disco en lugar de conectarse a MySQL.
    # Cuando reentrenescon nuevos datos, este snapshot se actualiza automáticamente.
    snapshot_cols = ["Education", "Default", "AssignedCredit"] + NUM_COLS
    snapshot = X.copy()
    snapshot["Default"]         = y_clf.values
    snapshot["AssignedCredit"]  = y_reg.values
    snapshot.to_parquet(ARTIFACTS_DIR / "data_snapshot.parquet", index=False)
    print(f"\n📸 Snapshot guardado: {len(snapshot):,} filas → artifacts/data_snapshot.parquet")

    print("\n" + "═" * 55)
    print("  RESUMEN CLASIFICADORES")
    print(pd.DataFrame(clf_summary).to_string(index=False))
    print(f"\n  ★ Mejor (AUC-ROC): {best_clf}")
    print("\n  RESUMEN REGRESORES")
    print(pd.DataFrame(reg_summary).to_string(index=False))
    print(f"\n  ★ Mejor (R²): {best_reg}")
    print("═" * 55)
    print(f"\n✅ Artefactos en '{ARTIFACTS_DIR}/'  —  {meta['trained_at']}")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  APP DE CRÉDITO — ENTRENAMIENTO MULTI-MODELO")
    print("=" * 55)

    engine = create_engine(
        f"mysql+pymysql://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['db']}?charset=utf8mb4"
    )

    df = load_data(engine)
    # df = load_data_from_csv("bankloan_data.csv")  # ← alternativa sin MySQL

    df = preprocess(df)
    X     = df[CAT_COLS + NUM_COLS]
    y_clf = df["Default"].astype(int)
    y_reg = df["AssignedCredit"].astype(float)

    run_training(X, y_clf, y_reg)
    print("\n🎉 Listo. Ejecuta: streamlit run app.py")
