"""
app.py  —  App de Crédito con Machine Learning (Streamlit)
===========================================================
Módulos:
    👤  Evaluación de cliente   → predicción individual con modelo seleccionable
    📊  Análisis exploratorio   → EDA desde MySQL (correlaciones, distribuciones…)
    🤖  Análisis de modelos     → métricas, curvas de aprendizaje, ROC, matrices…

Lanzar con:   streamlit run app.py
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import streamlit as st
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTES
# ══════════════════════════════════════════════════════════════════════════════

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
EDU_OPTIONS   = ["Bas", "Med", "SupInc", "SupCom", "Posg"]
EDU_LABELS    = {"Bas": "Básica", "Med": "Media", "SupInc": "Sup. Incompleta",
                 "SupCom": "Sup. Completa", "Posg": "Posgrado"}
PALETTE       = {"No Default": "#2ecc71", "Default": "#e74c3c"}
NUM_COLS = ["Age", "Employ", "Address", "Income",
            "Leverage", "Creddebt", "OthDebt", "MonthlyLoad", "OthDebtRatio"]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="App de Crédito ML", page_icon="🏦", layout="wide")

# ══════════════════════════════════════════════════════════════════════════════
# CARGA DE ARTEFACTOS (cacheado — solo se ejecuta una vez por sesión)
# ══════════════════════════════════════════════════════════════════════════════

def artifacts_ready() -> bool:
    return all((ARTIFACTS_DIR / f).exists() for f in [
        "model_metadata.json", "analysis_data.joblib"
    ])


@st.cache_resource
def load_artifacts():
    with open(ARTIFACTS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    analysis = joblib.load(ARTIFACTS_DIR / "analysis_data.joblib")
    # Cargar todos los pipelines de clasificadores y regresores
    clf_pipes, reg_pipes = {}, {}
    for name in meta["clf_names"]:
        path = ARTIFACTS_DIR / f"clf_{name.replace(' ', '_')}.joblib"
        if path.exists():
            clf_pipes[name] = joblib.load(path)
    for name in meta["reg_names"]:
        path = ARTIFACTS_DIR / f"reg_{name.replace(' ', '_')}.joblib"
        if path.exists():
            reg_pipes[name] = joblib.load(path)
    return meta, analysis, clf_pipes, reg_pipes


@st.cache_data
def load_db_data():
    """
    Carga el snapshot guardado durante el entrenamiento.
    No requiere MySQL — funciona en Streamlit Cloud sin ningún servidor.
    El snapshot se actualiza automáticamente cada vez que reentrenan train_model.py.
    """
    try:
        snapshot_path = ARTIFACTS_DIR / "data_snapshot.parquet"
        df = pd.read_parquet(snapshot_path)
        return df, None
    except Exception as e:
        return None, str(e)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — NAVEGACIÓN
# ══════════════════════════════════════════════════════════════════════════════

st.sidebar.image("https://img.icons8.com/fluency/96/bank-building.png", width=64)
st.sidebar.title("App de Crédito ML")
st.sidebar.caption("Sistema de evaluación crediticia")
st.sidebar.divider()

page = st.sidebar.radio(
    "Módulos",
    ["👤  Evaluación de cliente",
     "📊  Análisis exploratorio",
     "🤖  Análisis de modelos"],
)

# Verificar artefactos
if not artifacts_ready():
    st.error("⚠️ No se encontraron modelos entrenados.\n\n"
             "Ejecuta primero:\n```\npython train_model.py\n```")
    st.stop()

meta, analysis, clf_pipes, reg_pipes = load_artifacts()

st.sidebar.divider()
st.sidebar.caption(f"🕐 Entrenado: {meta.get('trained_at', 'N/A')}")
st.sidebar.caption(f"🏆 Mejor clf: **{meta.get('best_clf', '—')}**")
st.sidebar.caption(f"🏆 Mejor reg: **{meta.get('best_reg', '—')}**")

st.sidebar.divider()
st.sidebar.markdown("""
**Elaborado por:**<br>
**Diego Eduardo Enríquez Hernández**<br><br>
<a href="https://www.linkedin.com/in/diegoeduardoenriquezhernandez/" target="_blank">
    <img src="https://cdn-icons-png.flaticon.com/512/174/174857.png" width="26" style="vertical-align:middle"/>
    &nbsp; Ver perfil en LinkedIn
</a><br><br>
**Economics · ML/Data Science · Finance**
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# ── MÓDULO 1: EVALUACIÓN DE CLIENTE ──────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def page_prediction():
    st.title("👤 Evaluación de cliente")
    st.caption("Ingresa los datos del solicitante para obtener la predicción de riesgo.")

    # Selector de modelo
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        clf_choice = st.selectbox(
            "Modelo clasificador", list(clf_pipes.keys()),
            index=list(clf_pipes.keys()).index(meta["best_clf"])
            if meta["best_clf"] in clf_pipes else 0,
            help="Selecciona el modelo que realizará la predicción de Default"
        )
    with col_sel2:
        reg_choice = st.selectbox(
            "Modelo regresor", list(reg_pipes.keys()),
            index=list(reg_pipes.keys()).index(meta["best_reg"])
            if meta["best_reg"] in reg_pipes else 0,
            help="Selecciona el modelo que estimará el crédito asignado"
        )

    # Mostrar métricas del modelo seleccionado
    clf_m = analysis["classifiers"][clf_choice]["metrics"]
    reg_m = analysis["regressors"][reg_choice]["metrics"]
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("AUC-ROC (clf)",  clf_m["auc_roc"])
    mc2.metric("F1-Default",     clf_m["f1_default"])
    mc3.metric("R² (reg)",       reg_m["r2"])
    mc4.metric("MAE crédito",    f"${reg_m['mae']:,}")

    st.divider()
    st.subheader("📋 Datos del solicitante")

    c1, c2, c3 = st.columns(3)
    with c1:
        age       = st.number_input("Edad",               18, 90,   35, 1)
        education = st.selectbox("Educación", EDU_OPTIONS, format_func=lambda x: EDU_LABELS[x])
        employ    = st.number_input("Años de empleado",      0, 50,    5, 1)
    with c2:
        address   = st.number_input("Años en viviendo en el mismo domicilio ",   0, 50,    3, 1)
        income    = st.number_input("Ingreso mensual ($)",    0.0, 5000.0, 50.0, 1.0)
        leverage  = st.number_input("Apalancamiento",      0.0, 200.0, 10.0, 0.1,
                                    help="Deuda total / Ingreso")
    with c3:
        creddebt    = st.number_input("Deuda de crédito ($)", 0.0, 500.0, 2.0, 0.1)
        othdebt     = st.number_input("Otras deudas ($)",     0.0, 500.0, 3.0, 0.1)
        monthlyload = st.number_input("Carga mensual ($)",    0.0, 50.0,  0.5, 0.01)

    othdebt_ratio = othdebt / (income + 1e-9)
    st.caption(f"📐 OthDebtRatio calculado automáticamente: **{othdebt_ratio:.4f}**")
    st.divider()

    if st.button("🔍 Evaluar solicitud", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "Education":    education,
            "Age":          age,
            "Employ":       employ,
            "Address":      address,
            "Income":       income,
            "Leverage":     leverage,
            "Creddebt":     creddebt,
            "OthDebt":      othdebt,
            "MonthlyLoad":  monthlyload,
            "OthDebtRatio": othdebt_ratio,
        }])

        with st.spinner("Analizando..."):
            clf_pipe = clf_pipes[clf_choice]
            reg_pipe = reg_pipes[reg_choice]
            proba   = clf_pipe.predict_proba(input_df)[0, 1]
            pred    = int(clf_pipe.predict(input_df)[0])
            credito = float(reg_pipe.predict(input_df)[0])

        st.subheader("📊 Resultado")
        r1, r2, r3 = st.columns(3)
        label = "🔴 RIESGO ALTO" if pred == 1 else "🟢 BAJO RIESGO"
        r1.metric("Predicción", label)
        r2.metric("Probabilidad de Default", f"{proba*100:.1f}%")
        r3.metric("Crédito Asignado", f"${max(0, credito):,.0f}")

        st.progress(proba, text=f"Nivel de riesgo: {proba*100:.1f}%")

        if pred == 1:
            st.error(f"⚠️ Alta probabilidad de incumplimiento ({proba*100:.1f}%). "
                     f"Crédito sugerido con restricciones: **${max(0,credito):,.0f}**")
        else:
            st.success(f"✅ Solicitud favorable ({proba*100:.1f}% riesgo). "
                       f"Crédito asignado: **${max(0,credito):,.0f}**")

        with st.expander("Ver datos ingresados (JSON)"):
            st.json(input_df.to_dict(orient="records")[0])

# ══════════════════════════════════════════════════════════════════════════════
# ── MÓDULO 2: ANÁLISIS EXPLORATORIO ──────────────────────────────────────────
# Para añadir un nuevo gráfico: define una función plot_xxx(df) y llámala al final
# ══════════════════════════════════════════════════════════════════════════════

def plot_default_distribution(df):
    """Distribución de la variable objetivo."""
    st.subheader("🎯 Distribución de Default")
    counts = df["Default"].value_counts().rename({0: "No Default", 1: "Default"})
    pct    = counts / counts.sum() * 100

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("No Default", f"{counts.get(0, 0):,}  ({pct.get(0, 0):.1f}%)")
        st.metric("Default",    f"{counts.get(1, 0):,}  ({pct.get(1, 0):.1f}%)")

    with col2:
        fig, ax = plt.subplots(figsize=(5, 3))
        colors = [PALETTE["No Default"], PALETTE["Default"]]
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
               colors=colors, startangle=90, wedgeprops=dict(edgecolor="white"))
        ax.set_title("Proporción de clases")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def plot_numerical_histograms(df):
    """Histogramas de variables numéricas segmentados por Default."""
    st.subheader("📈 Distribución de variables numéricas por clase")
    cols = [c for c in NUM_COLS if c in df.columns]
    n_cols = 3
    n_rows = -(-len(cols) // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes[i]
        for val, label, color in [(0, "No Default", "#2ecc71"), (1, "Default", "#e74c3c")]:
            subset = df[df["Default"] == val][col].dropna()
            ax.hist(subset, bins=25, alpha=0.6, label=label, color=color, edgecolor="white")
        ax.set_title(col, fontsize=11)
        ax.set_xlabel("")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def plot_correlation_matrix(df):
    """Matriz de correlación de variables numéricas."""
    st.subheader("🔗 Matriz de correlación")
    num_df = df[[c for c in NUM_COLS if c in df.columns] + ["Default", "AssignedCredit"]
                 if "AssignedCredit" in df.columns else
                 [c for c in NUM_COLS if c in df.columns] + ["Default"]]
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(10, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, cbar_kws={"shrink": 0.8},
                linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Correlación de Pearson", fontsize=13)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def plot_boxplots_by_default(df):
    """Boxplots de variables clave segmentadas por Default."""
    st.subheader("📦 Boxplots por estado de Default")
    key_vars = ["Income", "Age", "Leverage", "Creddebt", "OthDebt", "MonthlyLoad"]
    key_vars = [c for c in key_vars if c in df.columns]

    n_cols = 3
    n_rows = -(-len(key_vars) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, n_rows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(key_vars):
        ax = axes[i]
        data = [df[df["Default"] == 0][col].dropna(),
                df[df["Default"] == 1][col].dropna()]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=2))
        bp["boxes"][0].set_facecolor("#2ecc71")
        bp["boxes"][1].set_facecolor("#e74c3c")
        ax.set_xticklabels(["No Default", "Default"])
        ax.set_title(col, fontsize=11)
        ax.grid(axis="y", alpha=0.3)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def plot_education_vs_default(df):
    """Tasa de default por nivel educativo."""
    st.subheader("🎓 Default por nivel educativo")
    edu_order = [e for e in ["Bas", "Med", "SupInc", "SupCom", "Posg"] if e in df["Education"].unique()]
    edu_stats = (
        df.groupby("Education")["Default"]
        .agg(["mean", "count"])
        .reindex(edu_order)
        .reset_index()
    )
    edu_stats.columns = ["Education", "TasaDefault", "Clientes"]
    edu_stats["TasaDefault"] *= 100

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()
    colors = ["#e74c3c" if t > 20 else "#f39c12" if t > 10 else "#2ecc71"
              for t in edu_stats["TasaDefault"]]
    ax1.bar(edu_stats["Education"], edu_stats["TasaDefault"], color=colors, alpha=0.85, label="Tasa Default (%)")
    ax2.plot(edu_stats["Education"], edu_stats["Clientes"], "o-", color="#2c3e50", linewidth=2, label="# Clientes")
    ax1.set_ylabel("Tasa de Default (%)", color="#c0392b")
    ax2.set_ylabel("Número de clientes", color="#2c3e50")
    ax1.set_xlabel("Nivel Educativo")
    ax1.set_title("Tasa de Default y volumen por educación")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def plot_income_vs_credit(df):
    """Scatter: Ingreso vs Crédito Asignado coloreado por Default."""
    if "AssignedCredit" not in df.columns:
        return
    st.subheader("💰 Ingreso vs Crédito Asignado")
    sample = df.sample(min(500, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(8, 5))
    for val, label, color in [(0, "No Default", "#2ecc71"), (1, "Default", "#e74c3c")]:
        sub = sample[sample["Default"] == val]
        ax.scatter(sub["Income"], sub["AssignedCredit"], c=color, label=label,
                   alpha=0.6, edgecolors="white", linewidths=0.4, s=50)
    ax.set_xlabel("Ingreso mensual")
    ax.set_ylabel("Crédito asignado")
    ax.set_title("Relación Ingreso — Crédito Asignado")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ── Para añadir más gráficas EDA: define plot_xxx(df) aquí y llámala abajo ──

def page_eda():
    st.title("📊 Análisis exploratorio")
    st.caption("Datos cargados en tiempo real desde MySQL.")

    df, err = load_db_data()
    if err:
        st.error(f"❌ No se encontró el snapshot de datos.\n\n"
                 f"Asegúrate de haber corrido `train_model.py` al menos una vez.\n\n"
                 f"Error: {err}")
        return

    st.success(f"✅ {len(df):,} registros cargados")

    # KPIs rápidos
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total clientes",     f"{len(df):,}")
    k2.metric("Tasa de Default",    f"{df['Default'].mean()*100:.1f}%")
    k3.metric("Ingreso promedio",   f"${df['Income'].mean():,.0f}")
    k4.metric("Edad promedio",      f"{df['Age'].mean():.0f} años")

    st.divider()

    # ── Gráficas — añade más funciones aquí ───────────────────────────────────
    plot_default_distribution(df)
    st.divider()
    plot_education_vs_default(df)
    st.divider()
    plot_numerical_histograms(df)
    st.divider()
    plot_boxplots_by_default(df)
    st.divider()
    plot_correlation_matrix(df)
    st.divider()
    plot_income_vs_credit(df)
    # ── Fin de gráficas EDA ───────────────────────────────────────────────────

# ══════════════════════════════════════════════════════════════════════════════
# ── MÓDULO 3: ANÁLISIS DE MODELOS ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _draw_learning_curve(lc_data, title, scoring_label, ax):
    ts = lc_data["train_sizes"]
    ax.plot(ts, lc_data["train_mean"], "o-", color="#3498db", label="Train (CV)")
    ax.fill_between(ts,
                    np.array(lc_data["train_mean"]) - np.array(lc_data["train_std"]),
                    np.array(lc_data["train_mean"]) + np.array(lc_data["train_std"]),
                    alpha=0.15, color="#3498db")
    ax.plot(ts, lc_data["val_mean"], "o-", color="#e67e22", label="Validación (CV)")
    ax.fill_between(ts,
                    np.array(lc_data["val_mean"]) - np.array(lc_data["val_std"]),
                    np.array(lc_data["val_mean"]) + np.array(lc_data["val_std"]),
                    alpha=0.15, color="#e67e22")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Tamaño del conjunto de entrenamiento")
    ax.set_ylabel(scoring_label)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)


def section_clf_summary():
    """Tabla resumen de todos los clasificadores."""
    st.subheader("📋 Resumen de clasificadores")
    df_sum = pd.DataFrame(analysis["clf_summary"])
    best   = meta["best_clf"]
    styled = df_sum.style.highlight_max(
        subset=["AUC-ROC", "Accuracy", "F1-Default", "F1-Macro"],
        color="#d5f5e3"
    ).highlight_min(subset=["Train (s)"], color="#fef9e7").format(precision=4)
    st.dataframe(styled, use_container_width=True)
    st.info(f"🏆 Mejor modelo por AUC-ROC: **{best}**")


def section_roc_curves():
    """Curvas ROC de todos los clasificadores en un solo gráfico."""
    st.subheader("📉 Curvas ROC — Comparativa")
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]

    for i, (name, data) in enumerate(analysis["classifiers"].items()):
        roc = data["roc"]
        ax.plot(roc["fpr"], roc["tpr"], lw=2.5,
                color=colors[i % len(colors)],
                label=f"{name}  (AUC = {roc['auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Curvas ROC — todos los modelos", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def section_confusion_matrices():
    """Matrices de confusión raw y normalizadas."""
    st.subheader("🧩 Matrices de confusión")
    names = list(analysis["classifiers"].keys())
    n_cols = min(3, len(names))
    n_rows = -(-len(names) // n_cols)

    tab_raw, tab_norm = st.tabs(["Raw (conteos)", "Normalizada (%)"])

    for tab, fmt_type in [(tab_raw, "raw"), (tab_norm, "norm")]:
        with tab:
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
            axes = np.array(axes).flatten()
            for i, name in enumerate(names):
                cm = np.array(analysis["classifiers"][name]["confusion_matrix"])
                if fmt_type == "norm":
                    cm_plot = cm.astype(float) / cm.sum(axis=1, keepdims=True)
                    fmt = ".2f"
                else:
                    cm_plot = cm
                    fmt = "d"
                sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap="Blues",
                            ax=axes[i], cbar=False,
                            xticklabels=["No Default", "Default"],
                            yticklabels=["No Default", "Default"])
                axes[i].set_title(name, fontsize=11)
                axes[i].set_xlabel("Predicho")
                axes[i].set_ylabel("Real")
            for j in range(len(names), len(axes)):
                fig.delaxes(axes[j])
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


def section_learning_curves_clf():
    """Curvas de aprendizaje de los clasificadores."""
    st.subheader("📚 Curvas de aprendizaje — Clasificadores")
    names = list(analysis["classifiers"].keys())
    n_cols = min(3, len(names))
    n_rows = -(-len(names) // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten()

    for i, name in enumerate(names):
        lc = analysis["classifiers"][name]["learning_curve"]
        _draw_learning_curve(lc, name, "AUC-ROC", axes[i])

    for j in range(len(names), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("💡 Si train >> validación → sobreajuste. "
               "Si ambas son bajas → subajuste. "
               "Ideal: ambas curvas convergen y son altas.")


def section_feature_importance_clf():
    """Importancia de variables para clasificadores que la soportan."""
    st.subheader("🔍 Importancia de variables — Clasificadores")
    names_with_imp = {n: d["feature_importance"]
                      for n, d in analysis["classifiers"].items()
                      if d.get("feature_importance")}
    if not names_with_imp:
        st.info("Ningún clasificador activo reporta importancia de variables.")
        return

    n_cols = min(2, len(names_with_imp))
    n_rows = -(-len(names_with_imp) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten()

    for i, (name, imp) in enumerate(names_with_imp.items()):
        sorted_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)
        feats, vals = zip(*sorted_imp)
        colors = ["#e74c3c" if v == max(vals) else "#3498db" for v in vals]
        axes[i].barh(feats[::-1], vals[::-1], color=colors[::-1])
        axes[i].set_title(name, fontsize=11)
        axes[i].set_xlabel("Importancia")
        axes[i].grid(axis="x", alpha=0.3)

    for j in range(len(names_with_imp), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def section_reg_summary():
    """Tabla resumen de regresores."""
    st.subheader("📋 Resumen de regresores")
    df_sum = pd.DataFrame(analysis["reg_summary"])
    best   = meta["best_reg"]
    styled = df_sum.style.highlight_max(subset=["R²", "CV R²"], color="#d5f5e3")\
                         .highlight_min(subset=["MAE", "RMSE"], color="#d5f5e3")\
                         .format({"R²": "{:.4f}", "CV R²": "{:.4f}",
                                  "MAE": "{:.2f}", "RMSE": "{:.2f}"})
    st.dataframe(styled, use_container_width=True)
    st.info(f"🏆 Mejor modelo por R²: **{best}**")


def section_regression_plots():
    """Gráficas de predicción vs real y residuos para regresores."""
    st.subheader("📐 Real vs Predicho — Regresores")
    names = list(analysis["regressors"].keys())
    n_cols = min(3, len(names))
    n_rows = -(-len(names) // n_cols)

    tab1, tab2 = st.tabs(["Real vs Predicho", "Distribución de residuos"])

    with tab1:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = np.array(axes).flatten()
        for i, name in enumerate(names):
            d = analysis["regressors"][name]
            y_true = np.array(d["y_true"])
            y_pred = np.array(d["y_pred"])
            axes[i].scatter(y_true, y_pred, alpha=0.4, s=20, color="#3498db", edgecolors="none")
            mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
            axes[i].plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Predicción perfecta")
            axes[i].set_title(f"{name}\nR²={d['metrics']['r2']:.3f}", fontsize=10)
            axes[i].set_xlabel("Valor real")
            axes[i].set_ylabel("Valor predicho")
            axes[i].legend(fontsize=8)
            axes[i].grid(alpha=0.3)
        for j in range(len(names), len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab2:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
        axes = np.array(axes).flatten()
        for i, name in enumerate(names):
            residuals = np.array(analysis["regressors"][name]["residuals"])
            axes[i].hist(residuals, bins=30, color="#9b59b6", edgecolor="white", alpha=0.85)
            axes[i].axvline(0, color="red", linestyle="--", lw=1.5)
            axes[i].set_title(f"{name} — Residuos", fontsize=10)
            axes[i].set_xlabel("Error (real − predicho)")
            axes[i].set_ylabel("Frecuencia")
            axes[i].grid(axis="y", alpha=0.3)
        for j in range(len(names), len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def section_learning_curves_reg():
    """Curvas de aprendizaje de los regresores."""
    st.subheader("📚 Curvas de aprendizaje — Regresores")
    names = list(analysis["regressors"].keys())
    n_cols = min(3, len(names))
    n_rows = -(-len(names) // n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten()

    for i, name in enumerate(names):
        lc = analysis["regressors"][name]["learning_curve"]
        _draw_learning_curve(lc, name, "R²", axes[i])

    for j in range(len(names), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def section_best_params():
    """Muestra los mejores hiperparámetros encontrados por GridSearch."""
    st.subheader("⚙️ Mejores hiperparámetros (GridSearchCV)")
    col_c, col_r = st.columns(2)

    with col_c:
        st.markdown("**Clasificadores**")
        for name, data in analysis["classifiers"].items():
            with st.expander(f"🔵 {name}  |  CV AUC = {data['cv_score']:.4f}"):
                # Limpiar prefijo "clf__" de los params
                clean = {k.replace("clf__", ""): v for k, v in data["best_params"].items()}
                st.json(clean)

    with col_r:
        st.markdown("**Regresores**")
        for name, data in analysis["regressors"].items():
            with st.expander(f"🟢 {name}  |  CV R² = {data['cv_score']:.4f}"):
                clean = {k.replace("reg__", ""): v for k, v in data["best_params"].items()}
                st.json(clean)


def page_model_analysis():
    st.title("🤖 Análisis de modelos")
    st.caption("Todos los resultados fueron pre-computados durante el entrenamiento.")

    tab_clf, tab_reg = st.tabs(["🔵 Clasificadores (Default)", "🟢 Regresores (Crédito)"])

    with tab_clf:
        section_clf_summary()
        st.divider()
        section_roc_curves()
        st.divider()
        section_confusion_matrices()
        st.divider()
        section_learning_curves_clf()
        st.divider()
        section_feature_importance_clf()
        st.divider()
        section_best_params()

    with tab_reg:
        section_reg_summary()
        st.divider()
        section_regression_plots()
        st.divider()
        section_learning_curves_reg()

# ══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════════════════════════════════════

if "👤" in page:
    page_prediction()
elif "📊" in page:
    page_eda()
elif "🤖" in page:
    page_model_analysis()
