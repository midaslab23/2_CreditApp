"""
Temis · Riesgo de crédito con machine learning
Ejecutar: streamlit run appcred.py

Páginas:
    Evaluar   riesgo de una solicitud, en vivo, con el modelo que se elija
    Cartera   los clientes con los que se entrenó (foto guardada, sin MySQL)
    Modelos   qué tan bien aciertan y en qué se fijan
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ui import balanza, viz
from ui import diseno as ui

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
NUM_COLS = ["Age", "Employ", "Address", "Income", "Leverage", "Creddebt", "OthDebt", "MonthlyLoad", "OthDebtRatio"]
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]

st.set_page_config(page_title="Temis | Riesgo de crédito", page_icon="assets/iconos/balanza.svg", layout="wide")

# dato: (valor inicial, límites para escribir, límites de la barra, paso, formato, ayuda)
# La barra cubre casi todos los clientes de la base; escribiendo se llega a los límites completos.
CAMPOS = {
    "Income": (50.0, (0.0, 5000.0), (10.0, 300.0), 1.0, "$%.0f mil", None),
    "Employ": (5, (0, 50), (0, 50), 1, "%d", None),
    "Creddebt": (2.0, (0.0, 500.0), (0.0, 20.0), 0.1, "$%.1f mil", None),
    "OthDebt": (3.0, (0.0, 500.0), (0.0, 30.0), 0.1, "$%.1f mil", None),
    "Leverage": (10.0, (0.0, 200.0), (0.0, 45.0), 0.1, "%.1f%%", "Apalancamiento: deuda total entre ingreso."),
    "MonthlyLoad": (0.5, (0.0, 50.0), (0.0, 2.5), 0.01, "$%.2f mil", "Lo que ya paga de deudas cada mes."),
    "Address": (3, (0, 50), (0, 50), 1, "%d", None),
    "Age": (35, (18, 90), (18, 90), 1, "%d", None),
}


# ════════════════════════════════════════════════════════════════════════════
#  DATOS Y MODELOS GUARDADOS
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Cargando modelos…")
def load_artifacts():
    with open(ARTIFACTS_DIR / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    analysis = joblib.load(ARTIFACTS_DIR / "analysis_data.joblib")

    def tuberias(prefijo: str, nombres: list[str]) -> dict:
        rutas = {n: ARTIFACTS_DIR / f"{prefijo}_{n.replace(' ', '_')}.joblib" for n in nombres}
        return {n: joblib.load(r) for n, r in rutas.items() if r.exists()}

    return meta, analysis, tuberias("clf", meta["clf_names"]), tuberias("reg", meta["reg_names"])


@st.cache_data
def load_db_data() -> pd.DataFrame:
    """Foto de los datos guardada al entrenar: la app publicada no necesita MySQL."""
    return pd.read_parquet(ARTIFACTS_DIR / "data_snapshot.parquet")


def fecha_entrenamiento() -> str:
    try:
        f = pd.Timestamp(meta["trained_at"])
    except (KeyError, ValueError):
        return "fecha no registrada"
    return f"{f.day} {MESES[f.month - 1]} {f.year}"


# ════════════════════════════════════════════════════════════════════════════
#  EVALUAR
# ════════════════════════════════════════════════════════════════════════════
def iniciar_estado() -> None:
    """Valores iniciales. Reasignarlos evita que Streamlit los borre al cambiar de página."""
    inicial = {f"d_{c}": v[0] for c, v in CAMPOS.items()}
    inicial |= {"d_Education": "Bas", "exactas": False, "m_clf": meta["best_clf"], "m_reg": meta["best_reg"],
                "ver": "Riesgo"}
    for clave, valor in inicial.items():
        st.session_state[clave] = st.session_state.get(clave, valor)


def _cambiar_captura() -> None:
    """Al volver a las barras, lo que quede fuera de su rango se ajusta al extremo más cercano."""
    if not st.session_state.exactas:
        for c, (_, _, (lo, hi), *_) in CAMPOS.items():
            st.session_state[f"d_{c}"] = min(max(st.session_state[f"d_{c}"], lo), hi)


def capturar() -> dict:
    for c, (_, escribir, barra, paso, formato, ayuda) in CAMPOS.items():
        if st.session_state.exactas:
            st.number_input(ui.VARIABLES[c], *escribir, step=paso, key=f"d_{c}", help=ayuda)
        else:
            st.slider(ui.VARIABLES[c], *barra, step=paso, format=formato, key=f"d_{c}", help=ayuda)
    st.selectbox("Educación", list(ui.EDUCACION), format_func=ui.EDUCACION.get, key="d_Education")
    st.toggle("Escribir cifras exactas", key="exactas", on_change=_cambiar_captura,
              help="Permite valores más allá de las barras. Los modelos no vieron clientes así: tómalos con cautela.")
    return {c: st.session_state[f"d_{c}"] for c in ("Education", *CAMPOS)}


def solicitud(d: dict) -> dict:
    """Las columnas que esperan los modelos, en su orden."""
    return {"Education": d["Education"], "Age": d["Age"], "Employ": d["Employ"], "Address": d["Address"],
            "Income": d["Income"], "Leverage": d["Leverage"], "Creddebt": d["Creddebt"], "OthDebt": d["OthDebt"],
            "MonthlyLoad": d["MonthlyLoad"], "OthDebtRatio": d["OthDebt"] / (d["Income"] + 1e-9)}


@st.cache_data
def cliente_promedio() -> dict:
    df = load_db_data()
    return {"Education": df["Education"].mode()[0], **{c: float(df[c].mean()) for c in CAMPOS}}


def que_inclina(d: dict, clf) -> list[tuple[str, float]]:
    """Cuántos puntos de riesgo aporta cada dato.

    Se cambia uno a la vez por el del cliente promedio y se mide cuánto se mueve
    la probabilidad. Sirve igual para los tres modelos.
    """
    prom = cliente_promedio()
    casos = [solicitud(d)] + [solicitud({**d, c: prom[c]}) for c in d]
    p = clf.predict_proba(pd.DataFrame(casos))[:, 1]
    aportes = [(c, float(p[0] - q) * 100) for c, q in zip(d, p[1:])]
    return sorted((a for a in aportes if abs(a[1]) >= 0.05), key=lambda a: -abs(a[1]))[:5]


def _valor(dato: str, valor) -> str:
    if dato == "Education":
        return ui.EDUCACION[valor]
    if dato in ("Age", "Employ", "Address"):
        return f"{valor} años" if valor != 1 else "1 año"
    if dato == "Leverage":
        return f"{valor:.1f}%"
    return ui.miles(valor, {"Income": 0, "MonthlyLoad": 2}.get(dato, 1))


def elegir_modelos() -> None:
    ui.titulo("modelos", "Con qué modelo")
    a, b = st.columns(2, gap="medium")
    with a:
        st.selectbox("Para el riesgo", list(clf_pipes), format_func=ui.modelo, key="m_clf")
        m = analysis["classifiers"][st.session_state.m_clf]["metrics"]
        ui.datos([(f"{m['auc_roc']}", "AUC-ROC"), (f"{m['f1_default']}", "F1 en los que no pagan")])
    with b:
        st.selectbox("Para el monto", list(reg_pipes), format_func=ui.modelo, key="m_reg")
        m = analysis["regressors"][st.session_state.m_reg]["metrics"]
        ui.datos([(f"{m['r2']}", "R²"), (ui.miles(m["mae"], 2), "error medio del crédito")])


def evaluar() -> None:
    st.title("¿Le prestarías a esta persona?")
    izq, der = st.columns([1, 2.45], gap="medium")
    with izq, st.container(key="tarjeta_datos"):
        ui.titulo("solicitante", "Quién lo pide")
        d = capturar()

    clf, reg = clf_pipes[st.session_state.m_clf], reg_pipes[st.session_state.m_reg]
    entrada = pd.DataFrame([solicitud(d)])
    riesgo = float(clf.predict_proba(entrada)[0, 1])
    alto = int(clf.predict(entrada)[0]) == 1
    credito = max(0.0, float(reg.predict(entrada)[0]))

    with der:
        with st.container(key="tarjeta_balanza"):
            balanza.mostrar(riesgo, alto, ui.miles(credito))
        with st.container(key="tarjeta_inclina"):
            ui.titulo("balanza", "Qué inclina la balanza")
            ui.nota("Los datos que más mueven el riesgo de esta persona frente a un cliente promedio.")
            filas = [(ui.VARIABLES[c], _valor(c, d[c]), p) for c, p in que_inclina(d, clf)]
            if filas:
                ui.inclinan(filas)
            else:
                ui.nota("Ninguno: es un cliente promedio.")
    with st.container(key="tarjeta_modelo"):
        elegir_modelos()
        with st.expander("Ver los datos que recibe el modelo"):
            st.json(entrada.to_dict(orient="records")[0])


# ════════════════════════════════════════════════════════════════════════════
#  CARTERA
# ════════════════════════════════════════════════════════════════════════════
def cartera() -> None:
    try:
        df = load_db_data()
    except (OSError, ValueError) as e:
        st.title("Cartera")
        st.error(f"No se encontró la foto de los datos. Corre `train_model.py` al menos una vez.\n\nDetalle: {e}")
        return
    tasa = df["Default"].mean() * 100
    pagaron, fallaron = int((df["Default"] == 0).sum()), int((df["Default"] == 1).sum())
    st.title(f"{tasa:.0f} de cada 100 no pagaron")
    ui.nota(f"Estos son los {len(df):,} clientes de los que aprendió Temis, tal como estaban al entrenar ({fecha_entrenamiento()}).")

    a, b = st.columns([1.25, 1], gap="medium")
    with a, st.container(key="tarjeta_cien", height="stretch"):
        ui.titulo("cartera", "Si fueran cien clientes")
        ui.cien_clientes(round(tasa))
        ui.leyenda([(f"Pagaron: {pagaron:,} ({100 - tasa:.1f}%)", ui.PAGA),
                    (f"No pagaron: {fallaron:,} ({tasa:.1f}%)", ui.NO_PAGA)])
        st.space("small")
        ui.datos([(ui.miles(df["Income"].mean()), "ingreso promedio"), (f"{df['Age'].mean():.0f} años", "edad promedio")])
    with b, st.container(key="tarjeta_educacion", height="stretch"):
        ui.titulo("solicitante", "No pagaron, según su educación")
        tasas = df.groupby("Education")["Default"].agg(["mean", "count"]).reindex(
            [e for e in ui.EDUCACION if e in set(df["Education"])]).reset_index()
        tasas.columns = ["Education", "TasaDefault", "Clientes"]
        tasas["TasaDefault"] *= 100
        st.altair_chart(viz.educacion(tasas), width="stretch")

    with st.container(key="tarjeta_datos_cartera"):
        ui.titulo("balanza", "En qué se distinguen los que pagan")
        ui.nota("Arriba, cuántos clientes hay en cada valor. Abajo, la caja marca a la mitad central de cada grupo, "
                "la línea oscura su mediana y los puntos los casos raros. Los montos van en miles.")
        ui.leyenda_pago()
        cols = [c for c in NUM_COLS if c in df.columns]
        for i in range(0, len(cols), 3):
            for espacio, c in zip(st.columns(3, gap="medium"), cols[i:i + 3]):
                with espacio:
                    ui.subtitulo(ui.VARIABLES[c])
                    st.altair_chart(viz.distribucion(df, c), width="stretch")

    con_credito = "AssignedCredit" in df.columns
    if con_credito:
        with st.container(key="tarjeta_ingreso"):
            ui.titulo("cartera", "A más ingreso, más crédito")
            muestra = df.sample(min(500, len(df)), random_state=42)
            ui.nota(f"Una muestra de {len(muestra)} clientes.")
            ui.leyenda_pago()
            st.altair_chart(viz.ingreso_credito(muestra), width="stretch")

    with st.container(key="tarjeta_correlacion"):
        ui.titulo("modelos", "Qué se mueve junto")
        ui.nota("Correlación de Pearson: cerca de 1 suben juntos, cerca de −1 uno sube cuando el otro baja, "
                "y cerca de 0 no hay relación en línea recta.")
        columnas = [c for c in NUM_COLS if c in df.columns] + ["Default"] + ["AssignedCredit"] * con_credito
        with st.container(key="deslizable"):
            st.altair_chart(viz.correlacion(df[columnas].corr()), width="stretch")


# ════════════════════════════════════════════════════════════════════════════
#  MODELOS
# ════════════════════════════════════════════════════════════════════════════
def _tabla(resumen: list[dict], suben: list[str], bajan: list[str], formatos: dict[str, str]) -> None:
    """Resumen de modelos con la mejor cifra de cada columna encendida."""
    t = pd.DataFrame(resumen).set_index("Modelo")
    mejor = {c: t[c].max() for c in suben} | {c: t[c].min() for c in bajan}
    cols = list(t.columns)
    ui.tabla(["Modelo", *cols],
             [(ui.modelo(n), ui.color(n), [format(t.at[n, c], formatos.get(c, ".4f")) for c in cols]) for n in t.index],
             [{i for i, c in enumerate(cols) if c in mejor and t.at[n, c] == mejor[c]} for n in t.index])


def _por_modelo(datos: dict, dibujar) -> None:
    """Un espacio por modelo, con su nombre arriba."""
    for espacio, (nombre, d) in zip(st.columns(len(datos), gap="medium"), datos.items()):
        with espacio:
            ui.leyenda([(ui.modelo(nombre), ui.color(nombre))])
            dibujar(nombre, d)


def _aprendizaje(datos: dict, medida: str) -> None:
    with st.container(key="tarjeta_aprendizaje"):
        ui.titulo("solicitante", "Cuánto le ayudan más clientes")
        ui.nota("La línea gris es su calificación con lo que ya vio; la de color, con clientes nuevos. Si están muy "
                "separadas, memorizó de más. Si las dos son bajas, le falta aprender. Lo ideal es que se junten arriba.")
        _por_modelo(datos, lambda n, d: st.altair_chart(
            viz.aprendizaje(d["learning_curve"], ui.color(n), medida), width="stretch"))


def _parametros(datos: dict, prefijo: str, medida: str) -> None:
    with st.expander("Parámetros con los que quedó cada modelo (GridSearchCV)", icon=":material/tune:"):
        def ver(_, d):
            ui.nota(f"{medida} en validación cruzada: {d['cv_score']:.4f}")
            st.json({k.replace(prefijo, ""): v for k, v in d["best_params"].items()})
        _por_modelo(datos, ver)


def _riesgo() -> None:
    datos, mejor = analysis["classifiers"], meta["best_clf"]
    with st.container(key="tarjeta_resumen"):
        ui.titulo("modelos", f"El mejor: {ui.modelo(mejor).lower()}")
        ui.nota("Gana por AUC-ROC, que mide qué tan bien ordena a los clientes de menor a mayor riesgo: "
                "0.5 es adivinar y 1 es acertar siempre.")
        _tabla(analysis["clf_summary"], ["AUC-ROC", "Accuracy", "F1-Default", "F1-Macro"], ["Train (s)"], {"Train (s)": ".2f"})
    with st.container(key="tarjeta_roc"):
        ui.titulo("balanza", "Detectar sin castigar a quien paga")
        ui.nota("Curva ROC: mientras más se acerca a la esquina de arriba a la izquierda, mejor. "
                "La línea punteada es adivinar al azar.")
        ui.leyenda([(f"{ui.modelo(n)}: AUC {d['roc']['auc']:.3f}", ui.color(n)) for n, d in datos.items()])
        st.altair_chart(viz.roc({n: d["roc"] for n, d in datos.items()}, mejor), width="stretch")
    with st.container(key="tarjeta_matrices"):
        ui.titulo("cartera", "En qué acierta y en qué falla")
        (tn, fp), (fn, tp) = datos[mejor]["confusion_matrix"]
        ui.nota(f"En la prueba con {meta['n_test']} clientes, el mejor modelo detectó a {tp} de los {fn + tp} que no pagaron "
                f"y marcó por error a {fp} de los {tn + fp} que sí. Aguamar son aciertos y rosa son errores.")
        forma = st.pills("Mostrar como", ["Clientes", "Porcentaje"], default="Clientes", required=True, label_visibility="collapsed")

        def ver(_, d):
            cm = np.array(d["confusion_matrix"])
            if forma == "Porcentaje":
                ui.matriz((cm / cm.sum(axis=1, keepdims=True)).tolist(), ".0%")
            else:
                ui.matriz(cm.tolist(), "d")
        _por_modelo(datos, ver)
    con_importancia = {n: d for n, d in datos.items() if d.get("feature_importance")}
    if con_importancia:
        with st.container(key="tarjeta_importancia"):
            ui.titulo("balanza", "En qué se fija cada modelo")
            ui.nota("Mientras más larga la barra, más pesa ese dato. Cada modelo tiene su propia escala.")
            _por_modelo(con_importancia, lambda n, d: st.altair_chart(
                viz.importancia(d["feature_importance"], ui.color(n)), width="stretch"))
    _aprendizaje(datos, "AUC-ROC")
    _parametros(datos, "clf__", "AUC")


def _monto() -> None:
    datos, mejor = analysis["regressors"], meta["best_reg"]
    with st.container(key="tarjeta_resumen"):
        ui.titulo("modelos", f"El mejor: {ui.modelo(mejor).lower()}")
        ui.nota("Gana por R², que dice cuánto de la diferencia entre créditos explica el modelo: 1 es todo. "
                "MAE y RMSE son su error, en miles; mientras menos, mejor.")
        _tabla(analysis["reg_summary"], ["R²", "CV R²"], ["MAE", "RMSE"], {"MAE": ".2f", "RMSE": ".2f", "Train (s)": ".2f"})
    with st.container(key="tarjeta_real"):
        ui.titulo("balanza", "Qué tan cerca queda del monto real")
        ui.nota("Cada punto es un cliente de la prueba. Sobre la línea punteada, el modelo acertó exacto.")
        _por_modelo(datos, lambda n, d: st.altair_chart(viz.real_predicho(d["y_true"], d["y_pred"], ui.color(n)), width="stretch"))
    with st.container(key="tarjeta_residuos"):
        ui.titulo("cartera", "De qué tamaño son sus errores")
        ui.nota("Lo ideal es una torre angosta en cero. A la derecha, el modelo se quedó corto; a la izquierda, se pasó.")
        _por_modelo(datos, lambda n, d: st.altair_chart(viz.residuos(d["residuals"], ui.color(n)), width="stretch"))
    _aprendizaje(datos, "R²")
    _parametros(datos, "reg__", "R²")


def modelos() -> None:
    st.title("¿Qué tan bien acierta?")
    ver = st.pills("Qué predice", ["Riesgo", "Monto"], key="ver", required=True, label_visibility="collapsed",
                   format_func={"Riesgo": "Si va a pagar", "Monto": "Cuánto prestarle"}.get)
    if ver == "Riesgo":
        _riesgo()
    else:
        _monto()


# ════════════════════════════════════════════════════════════════════════════
#  MENÚ
# ════════════════════════════════════════════════════════════════════════════
PAGINAS = [
    st.Page(evaluar, title="Evaluar", icon=":material/balance:", default=True),
    st.Page(cartera, title="Cartera", icon=":material/groups:", url_path="cartera"),
    st.Page(modelos, title="Modelos", icon=":material/insights:", url_path="modelos"),
]

ui.cargar_estilo()
if not all((ARTIFACTS_DIR / f).exists() for f in ("model_metadata.json", "analysis_data.joblib")):
    st.error("No se encontraron modelos entrenados. Ejecuta primero:\n```\npython train_model.py\n```")
    st.stop()
meta, analysis, clf_pipes, reg_pipes = load_artifacts()
iniciar_estado()
pagina = st.navigation(PAGINAS, position="top")
with st.container(key="menu_movil", horizontal=True, gap="xxsmall"):
    for p in PAGINAS:
        st.page_link(p, icon=None, width="content")
pagina.run()
ui.pie(f"Modelos entrenados el {fecha_entrenamiento()} con {meta['n_train']:,} clientes y probados con {meta['n_test']:,}. "
       "Los montos se leen en miles.")
