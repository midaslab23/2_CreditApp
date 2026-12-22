"""
Gráficas de Temis en Altair (ya viene con Streamlit).

Cada función recibe datos ya calculados y regresa una gráfica. Pagó siempre va
en aguamar y no pagó en rosa; cada modelo conserva su color.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from ui.diseno import EDUCACION, NO_PAGA, PAGA, TEXTO, TEXTO_2, VARIABLES, color, modelo

LINEA, GRIS, AVISO = "#30374B", "#5E6886", "#FFE04A"
CLASES = {0: ("Pagó", PAGA), 1: ("No pagó", NO_PAGA)}


def _terminar(g: alt.TopLevelMixin, margen: int = 40):
    return (
        g.configure(background="transparent", padding={"left": 0, "right": 6, "top": 6, "bottom": 4})
        .configure_view(stroke=None)
        .configure_axis(gridColor=LINEA, gridOpacity=0.7, domain=False, ticks=False, labelColor=TEXTO_2,
                        titleColor=TEXTO_2, labelFontSize=13, titleFontSize=13, titleFontWeight=400,
                        labelPadding=8, labelLimit=0)
        .configure_axisX(grid=False)
        # Espacio fijo a la izquierda: si la letra tarda en cargar, los rótulos no se cortan.
        .configure_axisY(minExtent=margen)
    )


def _neon(base: alt.Chart, tono: str, ancho: float = 3.5) -> list[alt.Chart]:
    """Línea con halo: tres trazos anchos y tenues debajo del principal."""
    return [base.mark_line(color=tono, strokeWidth=w, opacity=o, strokeJoin="round", tooltip=None)
            for w, o in ((18, 0.07), (11, 0.13), (6, 0.25))] + [
        base.mark_line(color=tono, strokeWidth=ancho, strokeJoin="round")]


def _clase(**extra) -> alt.Color:
    return alt.Color("clase:N", legend=None, scale=alt.Scale(
        domain=[n for n, _ in CLASES.values()], range=[c for _, c in CLASES.values()]), **extra)


# ── Cartera ──────────────────────────────────────────────────────────────────
def educacion(tasas: pd.DataFrame):
    """`tasas`: Education, TasaDefault (en %), Clientes."""
    d = tasas.assign(nivel=[EDUCACION[e].replace("Superior", "Sup.") for e in tasas.Education],
                     rotulo=[f"{t:.1f}%" for t in tasas.TasaDefault],
                     clientes=[f"{n:,} clientes" for n in tasas.Clientes])
    base = alt.Chart(d).encode(y=alt.Y("nivel:N", sort=None, title=None, axis=alt.Axis(labelColor=TEXTO, labelFontSize=14)))
    x = alt.X("TasaDefault:Q", axis=None, scale=alt.Scale(domain=[0, d.TasaDefault.max() * 1.75]))
    return _terminar(alt.layer(
        base.mark_bar(color=NO_PAGA, height=16, cornerRadius=8).encode(
            x=x, tooltip=[alt.Tooltip("nivel:N", title="Nivel"), alt.Tooltip("rotulo:N", title="No pagó"),
                          alt.Tooltip("Clientes:Q", format=",")]),
        base.mark_text(align="left", dx=10, dy=-7, color=TEXTO, fontSize=15, fontWeight=600).encode(x=x, text="rotulo:N"),
        base.mark_text(align="left", dx=10, dy=10, color=TEXTO_2, fontSize=12).encode(x=x, text="clientes:N"),
    ).properties(height=290), margen=128)


def _cajas(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Caja y bigotes a 1.5 veces el rango intercuartil; lo que queda fuera se dibuja como punto."""
    filas = []
    for clase, (nombre, _) in CLASES.items():
        v = df.loc[df.Default == clase, col].dropna()
        q1, q2, q3 = v.quantile([.25, .5, .75])
        dentro = v[v.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))]
        filas.append({"clase": nombre, "q1": q1, "q2": q2, "q3": q3, "lo": dentro.min(), "hi": dentro.max(),
                      "fuera": sorted(set(v) - set(dentro))})
    return pd.DataFrame(filas)


def distribucion(df: pd.DataFrame, col: str):
    """Histograma por clase y, debajo en la misma escala, la caja de cada una."""
    v = df[col].dropna()
    cortes = np.linspace(v.min(), v.max(), 26)
    barras = pd.concat([pd.DataFrame({
        "clase": nombre, "a": cortes[:-1], "b": cortes[1:],
        "n": np.histogram(df.loc[df.Default == clase, col].dropna(), bins=cortes)[0]})
        for clase, (nombre, _) in CLASES.items()])
    x = alt.X("a:Q", title=None, axis=alt.Axis(tickCount=4, format=".3~r"),
              scale=alt.Scale(domain=[float(cortes[0]), float(cortes[-1])], nice=False))
    # Las cajas van en la misma gráfica, debajo del cero, para compartir la escala de abajo.
    alto = float(barras.n.max())
    marcas = [m for m in (0, 50, 100, 200, 300, 400, 600, 800) if m <= alto]
    y = alt.Y("n:Q", stack=None, title=None, axis=alt.Axis(values=marcas),
              scale=alt.Scale(domain=[-0.42 * alto, alto], nice=False))
    cajas = _cajas(df, col)
    cajas["n"] = [-0.14 * alto, -0.32 * alto]
    puntos = cajas[["clase", "n", "fuera"]].explode("fuera").dropna().rename(columns={"fuera": "a"}).astype({"a": float})
    base = alt.Chart(cajas.drop(columns="fuera")).encode(y=y, color=_clase())
    en = lambda c: alt.X(f"{c}:Q")
    return _terminar(alt.layer(
        alt.Chart(barras).mark_bar(opacity=0.6, binSpacing=1).encode(
            x=x, x2="b:Q", y=y, y2=alt.datum(0), color=_clase(), tooltip=[
                "clase:N", alt.Tooltip("a:Q", title="Desde", format=".4~r"), alt.Tooltip("b:Q", title="Hasta", format=".4~r"),
                alt.Tooltip("n:Q", title="Clientes")]),
        alt.Chart(puntos).mark_circle(size=9, opacity=0.35).encode(x=x, y=y, color=_clase()),
        base.mark_rule(strokeWidth=1.5).encode(x=en("lo"), x2="hi:Q"),
        base.mark_bar(height=13, cornerRadius=4).encode(x=en("q1"), x2="q3:Q", tooltip=[
            "clase:N", alt.Tooltip("q1:Q", title="Una cuarta parte tiene menos de", format=".4~r"),
            alt.Tooltip("q2:Q", title="Mediana", format=".4~r"),
            alt.Tooltip("q3:Q", title="Una cuarta parte tiene más de", format=".4~r")]),
        base.mark_tick(thickness=3, size=13).encode(x=en("q2"), color=alt.value("#10131C")),
    ).properties(height=230))


def correlacion(corr: pd.DataFrame):
    """Solo la mitad de abajo: la otra repite los mismos números."""
    cols = list(corr.columns)
    d = pd.DataFrame([{"fila": VARIABLES[f], "col": VARIABLES[c], "r": float(corr.loc[f, c])}
                      for i, f in enumerate(cols) for c in cols[:i]])
    base = alt.Chart(d).encode(
        x=alt.X("col:N", sort=[VARIABLES[c] for c in cols], title=None, axis=alt.Axis(labelAngle=-40, labelOverlap=False)),
        y=alt.Y("fila:N", sort=[VARIABLES[c] for c in cols], title=None))
    return _terminar(alt.layer(
        base.mark_rect(cornerRadius=5, stroke="#181C29", strokeWidth=3).encode(
            color=alt.Color("r:Q", legend=None, scale=alt.Scale(domain=[-1, 0, 1], range=["#B48CFF", "#232839", PAGA])),
            tooltip=["fila:N", "col:N", alt.Tooltip("r:Q", format=".2f", title="Correlación")]),
        base.mark_text(fontSize=13).encode(text=alt.Text("r:Q", format=".2f"), color=alt.condition(
            "datum.r > .45", alt.value("#03201C"), alt.value(TEXTO))),
    ).properties(height=500), margen=160)


def ingreso_credito(muestra: pd.DataFrame):
    d = muestra.assign(clase=muestra.Default.map(lambda v: CLASES[v][0]))[["Income", "AssignedCredit", "clase"]]
    return _terminar(alt.Chart(d).mark_circle(size=55, opacity=0.6).encode(
        x=alt.X("Income:Q", title="Ingreso mensual (miles)"), y=alt.Y("AssignedCredit:Q", title="Crédito asignado (miles)"),
        color=_clase(), tooltip=["clase:N", alt.Tooltip("Income:Q", title="Ingreso"),
                                 alt.Tooltip("AssignedCredit:Q", title="Crédito")]).properties(height=400))


# ── Modelos ──────────────────────────────────────────────────────────────────
def roc(curvas: dict[str, dict], ganador: str):
    pct = alt.Axis(format="%", tickCount=5)
    x = alt.X("fpr:Q", title="Clientes que sí pagan, marcados por error", axis=pct)
    y = alt.Y("tpr:Q", title="Clientes que no pagan, detectados", axis=pct)
    capas = [alt.Chart(pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})).mark_line(
        color=GRIS, strokeDash=[5, 5], strokeWidth=1.5).encode(x=x, y=y)]
    for nombre in sorted(curvas, key=lambda n: n == ganador):
        base = alt.Chart(pd.DataFrame({"fpr": curvas[nombre]["fpr"], "tpr": curvas[nombre]["tpr"]})).encode(
            x=x, y=y, order="tpr:Q", tooltip=[alt.Tooltip("fpr:Q", format=".1%"), alt.Tooltip("tpr:Q", format=".1%")])
        capas += _neon(base, color(nombre)) if nombre == ganador else [base.mark_line(color=color(nombre), strokeWidth=2)]
    return _terminar(alt.layer(*capas).properties(height=400))


def aprendizaje(lc: dict, tono: str, medida: str):
    """Con qué calificación sale el modelo según cuántos clientes vio."""
    d = pd.concat([pd.DataFrame({"serie": s, "n": lc["train_sizes"], "m": np.array(lc[f"{k}_mean"]),
                                 "lo": np.array(lc[f"{k}_mean"]) - np.array(lc[f"{k}_std"]),
                                 "hi": np.array(lc[f"{k}_mean"]) + np.array(lc[f"{k}_std"])})
                   for s, k in (("Con lo que ya vio", "train"), ("Con clientes nuevos", "val"))])
    escala = alt.Color("serie:N", legend=None, scale=alt.Scale(
        domain=["Con lo que ya vio", "Con clientes nuevos"], range=[TEXTO_2, tono]))
    x = alt.X("n:Q", title="Clientes para entrenar", axis=alt.Axis(tickCount=3), scale=alt.Scale(zero=False))
    base = alt.Chart(d).encode(x=x, color=escala)
    y = alt.Y("m:Q", title=medida, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4))
    return _terminar(alt.layer(
        base.mark_area(opacity=0.16).encode(y=alt.Y("lo:Q", title=medida, scale=alt.Scale(zero=False)), y2="hi:Q"),
        base.mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=36, filled=True)).encode(y=y, tooltip=[
            "serie:N", alt.Tooltip("n:Q", title="Clientes"), alt.Tooltip("m:Q", title=medida, format=".3f")]),
    ).properties(height=230))


def importancia(valores: dict[str, float], tono: str):
    d = pd.DataFrame({"v": [VARIABLES.get(k, k) for k in valores], "x": list(valores.values())})
    d["o"] = np.where(d.x == d.x.max(), 1.0, 0.5)
    return _terminar(alt.Chart(d).mark_bar(color=tono, height=11, cornerRadius=6).encode(
        x=alt.X("x:Q", axis=alt.Axis(tickCount=3), title=None), y=alt.Y("v:N", sort="-x", title=None),
        opacity=alt.Opacity("o:Q", scale=None), tooltip=[
            alt.Tooltip("v:N", title="Dato"), alt.Tooltip("x:Q", title="Importancia", format=".4f")]).properties(height=290), margen=160)


def real_predicho(real: list[float], predicho: list[float], tono: str):
    d = pd.DataFrame({"real": real, "pred": predicho})
    lim = [float(d.min().min()), float(d.max().max())]
    x, y = alt.X("real:Q", title="Crédito real (miles)"), alt.Y("pred:Q", title="Lo que dijo el modelo", axis=alt.Axis(tickCount=5))
    return _terminar(alt.layer(
        alt.Chart(pd.DataFrame({"real": lim, "pred": lim})).mark_line(
            color=NO_PAGA, strokeDash=[5, 4], strokeWidth=1.5).encode(x=x, y=y),
        alt.Chart(d).mark_circle(color=tono, size=30, opacity=0.55).encode(x=x, y=y, tooltip=[
            alt.Tooltip("real:Q", title="Real", format=",.1f"), alt.Tooltip("pred:Q", title="Modelo", format=",.1f")]),
    ).properties(height=260))


def residuos(errores: list[float], tono: str):
    n, cortes = np.histogram(errores, bins=30)
    d = pd.DataFrame({"a": cortes[:-1], "b": cortes[1:], "n": n})
    return _terminar(alt.layer(
        alt.Chart(d).mark_bar(color=tono, opacity=0.8, binSpacing=1).encode(
            x=alt.X("a:Q", title="Error (real menos modelo, en miles)", axis=alt.Axis(tickCount=5)), x2="b:Q",
            y=alt.Y("n:Q", title="Clientes", axis=alt.Axis(tickCount=4)), y2=alt.datum(0), tooltip=[
                alt.Tooltip("a:Q", title="Desde", format=".1f"), alt.Tooltip("b:Q", title="Hasta", format=".1f"),
                alt.Tooltip("n:Q", title="Clientes")]),
        alt.Chart(pd.DataFrame({"a": [0]})).mark_rule(color=NO_PAGA, strokeDash=[5, 4], strokeWidth=1.5).encode(x="a:Q"),
    ).properties(height=260))


def nombres(claves) -> list[tuple[str, str]]:
    """Leyenda de modelos: (nombre, color)."""
    return [(modelo(c), color(c)) for c in claves]
