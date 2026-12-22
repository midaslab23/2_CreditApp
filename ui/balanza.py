"""La balanza de Temis: se inclina con la probabilidad que da el modelo."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

_ASSETS = Path(__file__).resolve().parents[1] / "assets"


def mostrar(riesgo: float, alto: bool, monto: str) -> None:
    """`riesgo` de 0 a 1; `alto` es la clase que predijo el modelo."""
    componente = st.components.v2.component(
        "temis_balanza", html='<div class="balanza"></div>',
        css=(_ASSETS / "balanza.css").read_text(encoding="utf-8"),
        js=(_ASSETS / "balanza.js").read_text(encoding="utf-8"))
    componente(data={"riesgo": riesgo, "alto": alto, "monto": monto}, key="balanza")
