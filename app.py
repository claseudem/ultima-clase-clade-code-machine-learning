import streamlit as st

st.set_page_config(page_title="Aprobación de préstamos", page_icon="💰", layout="wide")

pagina_explicacion = st.Page(
    "views/explicacion.py", title="Cómo se armó el modelo", icon="📘", default=True
)
pagina_uso = st.Page("views/usar_modelo.py", title="Evaluar un cliente nuevo", icon="🧮")

nav = st.navigation([pagina_explicacion, pagina_uso])
nav.run()
