import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app_cache import obtener_resultado  # noqa: E402
from modelo_utils import predecir_cliente  # noqa: E402

COLOR_GOOD = "#0ca30c"
COLOR_WARNING = "#fab219"
COLOR_CRITICAL = "#d03b3b"

resultado = obtener_resultado()
df = resultado.df

st.title("🧮 Evaluar un cliente nuevo")
st.markdown(
    "Cargá los datos de la solicitud y el modelo entrenado en la página anterior estima "
    "la probabilidad de que el préstamo sea **aprobado**. Es el mismo modelo — no se "
    "reentrena acá."
)

with st.form("form_cliente"):
    st.markdown("**Datos del solicitante**")
    c1, c2, c3 = st.columns(3)
    with c1:
        no_of_dependents = st.number_input("Personas a cargo", min_value=0, max_value=10, value=2, step=1)
    with c2:
        education = st.selectbox("Educación", options=["Graduate", "Not Graduate"], format_func=lambda v: "Graduado" if v == "Graduate" else "No graduado")
    with c3:
        self_employed = st.selectbox("Trabajador independiente", options=["No", "Yes"], format_func=lambda v: "Sí" if v == "Yes" else "No")

    st.markdown("**Datos del préstamo**")
    c4, c5, c6 = st.columns(3)
    with c4:
        income_annum = st.number_input("Ingreso anual ($)", min_value=0, max_value=15_000_000, value=5_000_000, step=100_000, format="%d")
    with c5:
        loan_amount = st.number_input("Monto solicitado ($)", min_value=0, max_value=40_000_000, value=12_000_000, step=100_000, format="%d")
    with c6:
        loan_term = st.selectbox("Plazo (años)", options=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20], index=4)

    cibil_score = st.slider(
        "Score crediticio (CIBIL)", min_value=300, max_value=900, value=650,
        help="La variable con más peso en el modelo — ver la página anterior.",
    )

    st.markdown("**Activos declarados**")
    c7, c8, c9, c10 = st.columns(4)
    with c7:
        residential_assets_value = st.number_input("Residenciales ($)", min_value=0, max_value=30_000_000, value=4_000_000, step=100_000, format="%d")
    with c8:
        commercial_assets_value = st.number_input("Comerciales ($)", min_value=0, max_value=20_000_000, value=2_000_000, step=100_000, format="%d")
    with c9:
        luxury_assets_value = st.number_input("De lujo ($)", min_value=0, max_value=40_000_000, value=8_000_000, step=100_000, format="%d")
    with c10:
        bank_asset_value = st.number_input("Bancarios ($)", min_value=0, max_value=15_000_000, value=3_000_000, step=100_000, format="%d")

    enviado = st.form_submit_button("Predecir", type="primary", width="stretch")

if enviado:
    pred, proba = predecir_cliente(
        resultado,
        no_of_dependents=no_of_dependents,
        income_annum=income_annum,
        loan_amount=loan_amount,
        loan_term=loan_term,
        cibil_score=cibil_score,
        residential_assets_value=residential_assets_value,
        commercial_assets_value=commercial_assets_value,
        luxury_assets_value=luxury_assets_value,
        bank_asset_value=bank_asset_value,
        education_graduate=1 if education == "Graduate" else 0,
        self_employed_flag=1 if self_employed == "Yes" else 0,
    )
    ratio = loan_amount / income_annum if income_annum else float("inf")

    st.divider()
    col_resultado, col_gauge = st.columns([1, 1.4])

    with col_resultado:
        if pred == 1:
            st.success("✅ **Predicción: préstamo aprobado**", icon="✅")
        else:
            st.error("⛔ **Predicción: préstamo rechazado**", icon="⛔")

        st.metric("Probabilidad de aprobación", f"{proba:.0%}")
        st.metric("Monto / ingreso", f"{ratio:.1f}x")
        st.caption(
            "Esta es la probabilidad que el modelo asigna a la clase 'aprobado', no una "
            "certeza. Recordá las limitaciones descriptas en la página anterior — en "
            "particular, que el modelo se apoya fuertemente en el score crediticio."
        )

    with col_gauge:
        color_aguja = COLOR_CRITICAL if proba < 0.4 else COLOR_WARNING if proba < 0.7 else COLOR_GOOD
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%", "font": {"size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#898781"},
                    "bar": {"color": color_aguja, "thickness": 0.35},
                    "bgcolor": "#fcfcfb",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 40], "color": "#f6dcd6"},
                        {"range": [40, 70], "color": "#fcecc7"},
                        {"range": [70, 100], "color": "#d8ecd8"},
                    ],
                },
                title={"text": "Probabilidad de aprobación", "font": {"size": 14, "color": "#52514e"}},
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=40, b=10, l=20, r=20),
            height=260,
        )
        st.plotly_chart(fig_gauge, width="stretch")

    st.subheader("Dónde cae esta solicitud respecto del dataset de entrenamiento")
    df_plot = df.copy()
    df_plot["Resultado"] = df_plot["aprobado"].map({1: "Aprobado", 0: "Rechazado"})

    fig_ctx = px.scatter(
        df_plot,
        x="cibil_score",
        y="loan_amount",
        color="Resultado",
        color_discrete_map={"Aprobado": COLOR_GOOD, "Rechazado": COLOR_CRITICAL},
        labels={"cibil_score": "Score crediticio (CIBIL)", "loan_amount": "Monto del préstamo"},
        opacity=0.35,
    )
    fig_ctx.add_trace(
        go.Scatter(
            x=[cibil_score],
            y=[loan_amount],
            mode="markers",
            marker=dict(size=18, color="#4a3aa7", symbol="star", line=dict(width=1, color="white")),
            name="Solicitud nueva",
        )
    )
    fig_ctx.update_layout(
        legend_title_text="",
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#e1e0d9"),
        yaxis=dict(gridcolor="#e1e0d9", tickformat=",.0f"),
        margin=dict(t=10),
    )
    st.plotly_chart(fig_ctx, width="stretch")
    st.caption(
        "La estrella violeta es la solicitud que acabás de cargar, comparada contra las "
        f"{len(df):,} solicitudes usadas para entrenar el modelo. El eje horizontal "
        "(score crediticio) es la variable con más peso en la predicción."
    )
