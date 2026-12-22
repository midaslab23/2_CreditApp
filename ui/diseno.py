"""Piezas visuales de Temis. Solo presentación: aquí no se calcula nada.

Todo texto se escapa antes de entrar al HTML, para que un dato nunca se
interprete como código.
"""
from __future__ import annotations

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
ICONOS = RAIZ / "assets" / "iconos"

TEXTO, TEXTO_2 = "#F6F3EC", "#B4BACB"
PAGA, NO_PAGA, ALZA = "#4EE0C9", "#FF7A8F", "#B7F542"

# Cada modelo conserva su nombre y su color en toda la app.
MODELOS = {
    "Logistic Regression": ("Regresión logística", "#4EE0C9"),
    "Ridge": ("Regresión Ridge", "#4DA8FF"),
    "Random Forest": ("Bosque aleatorio", "#B48CFF"),
    "Gradient Boosting": ("Gradient boosting", "#FFA53D"),
}
VARIABLES = {
    "Education": "Educación", "Age": "Edad", "Employ": "Años en su empleo", "Address": "Años en su domicilio",
    "Income": "Ingreso mensual", "Leverage": "Deuda contra ingreso", "Creddebt": "Deuda de crédito",
    "OthDebt": "Otras deudas", "MonthlyLoad": "Carga mensual", "OthDebtRatio": "Otras deudas / ingreso",
    "Default": "No pagó", "AssignedCredit": "Crédito asignado",
}
EDUCACION = {"Bas": "Básica", "Med": "Media", "SupInc": "Superior incompleta",
             "SupCom": "Superior completa", "Posg": "Posgrado"}


def modelo(clave: str) -> str:
    return MODELOS.get(clave, (clave, TEXTO))[0]


def color(clave: str) -> str:
    return MODELOS.get(clave, (clave, TEXTO))[1]


def miles(valor: float, decimales: int = 0) -> str:
    """Montos de la base, que se leen en miles: 47 -> $47 mil."""
    return f"${valor:,.{decimales}f} mil"


def cargar_estilo() -> None:
    """Aplica assets/style.css y el logo. Llamar una vez, tras set_page_config."""
    st.html(RAIZ / "assets" / "style.css")
    st.logo(str(ICONOS / "logo_temis.svg"), size="large")


def titulo(icono: str, texto: str) -> None:
    """Título de tarjeta con su pictograma neón (nombre del SVG sin extensión)."""
    # st.html elimina los <svg> en línea; como imagen incrustada sí se conservan.
    datos = b64encode((ICONOS / f"{icono}.svg").read_bytes()).decode("ascii")
    st.html(f'<div class="d-titulo"><img src="data:image/svg+xml;base64,{datos}" alt="">'
            f'<span role="heading" aria-level="2">{escape(texto)}</span></div>')


def subtitulo(texto: str) -> None:
    st.html(f'<div class="d-sub" role="heading" aria-level="3">{escape(texto)}</div>')


def nota(texto: str) -> None:
    st.html(f'<div class="d-nota">{escape(texto)}</div>')


def datos(pares: list[tuple[str, str]]) -> None:
    """Cifras secundarias en fila: (valor, etiqueta)."""
    st.html('<div class="d-datos">' + "".join(
        f"<div><b>{escape(v)}</b><span>{escape(e)}</span></div>" for v, e in pares) + "</div>")


def leyenda(series: list[tuple[str, str]]) -> None:
    """(nombre, color) de cada serie."""
    st.html('<div class="d-leyenda">' + "".join(
        f'<span><i style="background: {c}"></i>{escape(n)}</span>' for n, c in series) + "</div>")


def leyenda_pago() -> None:
    leyenda([("Pagó", PAGA), ("No pagó", NO_PAGA)])


def inclinan(filas: list[tuple[str, str, float]]) -> None:
    """(dato, valor capturado, puntos de riesgo) como pesas a cada lado."""
    mayor = max((abs(p) for *_, p in filas), default=0) or 1
    cuerpo = ""
    for nombre, valor, puntos in filas:
        ancho = f"{abs(puntos) / mayor * 100:.1f}%"
        signo = "+" if puntos > 0 else "−"
        favor, contra = ("0", ancho) if puntos > 0 else (ancho, "0")
        cuerpo += (f'<div class="d-pesa"><p><i style="width: {favor}"></i></p><div>{escape(nombre)}'
                   f"<b>{escape(valor)} · {signo}{abs(puntos):.1f} pts</b></div>"
                   f'<p><i style="width: {contra}"></i></p></div>')
    st.html(f'<div class="d-lados"><span>Baja el riesgo</span><span>Sube el riesgo</span></div>{cuerpo}')


def cien_clientes(no_pagan: int) -> None:
    """Cien puntos: los que no pagaron, encendidos en rosa."""
    st.html(f'<div class="d-cien" role="img" aria-label="{no_pagan} de cada 100 clientes no pagaron">'
            + '<i class="no"></i>' * no_pagan + "<i></i>" * (100 - no_pagan) + "</div>")


def tabla(encabezados: list[str], filas: list[tuple[str, str, list[str]]], mejores: list[set[int]]) -> None:
    """(nombre, color, valores) por renglón; `mejores` marca las celdas ganadoras de cada renglón."""
    cuerpo = "".join(
        f'<tr><th scope="row"><i class="raya" style="display: inline-block; margin-right: 10px; background: {c}"></i>{escape(n)}</th>'
        + "".join(f'<td class="{"mejor" if i in m else ""}">{escape(v)}</td>' for i, v in enumerate(vals)) + "</tr>"
        for (n, c, vals), m in zip(filas, mejores))
    cabeza = "".join(f"<th>{escape(e)}</th>" for e in encabezados)
    st.html(f'<div class="d-tabla"><table><thead><tr>{cabeza}</tr></thead><tbody>{cuerpo}</tbody></table></div>')


def matriz(celdas: list[list[float]], formato: str) -> None:
    """Matriz de confusión: aciertos en aguamar, errores en rosa; más intenso, más casos."""
    mayor = max(max(f) for f in celdas) or 1
    cuerpo = ""
    for i, real in enumerate(("Pagó", "No pagó")):
        cuerpo += f'<tr><th scope="row">{real}</th>'
        for j in range(2):
            v, tono = celdas[i][j], "78, 224, 201" if i == j else "255, 122, 143"
            cuerpo += f'<td style="background: rgba({tono}, {.08 + .37 * v / mayor:.2f})">{format(v, formato)}</td>'
        cuerpo += "</tr>"
    st.html('<table class="d-matriz"><thead><tr><th></th><th>El modelo dijo: paga</th>'
            f"<th>El modelo dijo: no paga</th></tr></thead><tbody>{cuerpo}</tbody></table>")


def pie(fuente: str) -> None:
    """Fuente, crédito y aviso, al final de todas las páginas."""
    st.html(
        f'<div class="d-pie">{escape(fuente)} Proyecto de demostración, no es una oferta de crédito.<br>'
        'Elaborado por Diego Eduardo Enríquez Hernández · <a href="https://www.linkedin.com/in/diegoeduardoenriquezhernandez/" '
        'target="_blank" rel="noopener">LinkedIn</a> · Economics · ML/Data Science · Finance</div>')
