"""Envoltorio cacheado de modelo_utils.entrenar para usar dentro de la app Streamlit."""

import streamlit as st

from modelo_utils import ResultadoEntrenamiento, entrenar


@st.cache_resource
def obtener_resultado() -> ResultadoEntrenamiento:
    return entrenar()
