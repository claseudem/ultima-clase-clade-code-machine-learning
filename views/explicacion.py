import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app_cache import obtener_resultado  # noqa: E402
from modelo_utils import FEATURE_LABELS, FEATURES_NUMERICAS  # noqa: E402

COLOR_APROBADO = "#0ca30c"
COLOR_RECHAZADO = "#d03b3b"
COLOR_POSITIVO = "#2a78d6"
COLOR_NEGATIVO = "#e34948"
COLOR_BASE = "#c3c2b7"
COLOR_MUTED = "#898781"

resultado = obtener_resultado()
df = resultado.df

st.title("📘 Cómo se armó este modelo de aprobación de préstamos")
st.markdown(
    "Esta página documenta, paso a paso, las decisiones y los supuestos detrás del "
    "dataset y del modelo. La idea es que el resultado de la página siguiente "
    "(*Evaluar un cliente nuevo*) no se use como caja negra."
)

st.divider()

# ----------------------------------------------------------------------------
st.header("1. El dataset")
st.markdown(
    f"""
Es un dataset público de tipo *Loan Approval Prediction* (`data/loan_approval_dataset.csv`),
con **{len(df):,} solicitudes de préstamo** ya resueltas. **Importante:** esto predice si un
préstamo fue **aprobado o rechazado**, no si la persona terminó pagando — son dos preguntas
distintas, y conviene no confundirlas al leer los resultados.

Cada fila trae estas columnas:
"""
)

tabla_columnas = pd.DataFrame(
    {
        "Columna original": [
            "no_of_dependents",
            "education",
            "self_employed",
            "income_annum",
            "loan_amount",
            "loan_term",
            "cibil_score",
            "residential_assets_value",
            "commercial_assets_value",
            "luxury_assets_value",
            "bank_asset_value",
            "loan_status",
        ],
        "Qué representa": [
            "Personas a cargo del solicitante",
            "Graduado universitario o no",
            "Si trabaja de forma independiente",
            "Ingreso anual declarado",
            "Monto del préstamo solicitado",
            "Plazo del préstamo, en años",
            "Score crediticio (300–900, tipo credit score)",
            "Valor de activos residenciales",
            "Valor de activos comerciales",
            "Valor de activos de lujo",
            "Valor de activos bancarios",
            "Resultado: Approved / Rejected — es el target",
        ],
    }
)
st.dataframe(tabla_columnas, width="stretch", hide_index=True)

st.markdown(
    """
**Limpieza necesaria antes de usarlo:** el CSV trae espacios de más en los nombres de
columna y en varios valores de texto (`" Approved"`, `" Graduate"`, etc. — un problema común
en datasets reales). `modelo_utils.cargar_datos()` los recorta, y además:

- convierte `education` → `education_graduate` (1 si es `Graduate`, 0 si no),
- convierte `self_employed` → `self_employed_flag` (1 si es `Yes`, 0 si no),
- convierte `loan_status` → `aprobado` (1 si es `Approved`, 0 si es `Rejected`) — esta es
  la variable objetivo.

`loan_id` no se usa como feature: es un identificador correlativo, no aporta información
sobre el préstamo.
"""
)

with st.expander(f"Ver una muestra de las {len(df):,} filas"):
    st.dataframe(df.sample(15, random_state=42), width="stretch", hide_index=True)

col_balance, col_cibil = st.columns(2)

with col_balance:
    st.subheader("Balance de clases")
    conteo = df["aprobado"].map({1: "Aprobado", 0: "Rechazado"}).value_counts()
    fig_balance = go.Figure(
        go.Bar(
            x=conteo.index,
            y=conteo.values,
            marker_color=[
                COLOR_APROBADO if c == "Aprobado" else COLOR_RECHAZADO for c in conteo.index
            ],
            text=conteo.values,
            textposition="outside",
        )
    )
    fig_balance.update_layout(
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(title="Cantidad de solicitudes", gridcolor="#e1e0d9"),
        xaxis=dict(title=""),
        margin=dict(t=10),
        height=320,
    )
    st.plotly_chart(fig_balance, width="stretch")
    st.caption(
        f"{conteo['Aprobado']:,} aprobados vs. {conteo['Rechazado']:,} rechazados — "
        "está razonablemente balanceado, no hace falta técnica especial para clases desbalanceadas."
    )

with col_cibil:
    st.subheader("La variable que más separa a los dos grupos")
    df_plot = df.copy()
    df_plot["Resultado"] = df_plot["aprobado"].map({1: "Aprobado", 0: "Rechazado"})
    fig_cibil = px.box(
        df_plot,
        x="Resultado",
        y="cibil_score",
        color="Resultado",
        color_discrete_map={"Aprobado": COLOR_APROBADO, "Rechazado": COLOR_RECHAZADO},
        points=False,
        labels={"cibil_score": "Score crediticio (CIBIL)"},
    )
    fig_cibil.update_layout(
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(title=""),
        yaxis=dict(gridcolor="#e1e0d9"),
        margin=dict(t=10),
        height=320,
    )
    st.plotly_chart(fig_cibil, width="stretch")
    st.caption(
        "cibil_score casi separa las dos clases por sí solo: rechazados rondan los 300–500, "
        "aprobados los 650–850. Ya anticipa lo que va a mostrar el gráfico de coeficientes más abajo."
    )

st.divider()

# ----------------------------------------------------------------------------
st.header("2. El modelo: regresión logística")
st.markdown(
    """
Se eligió una **regresión logística** (`sklearn.linear_model.LogisticRegression`) porque:

- Es el punto de partida estándar para clasificación binaria (aprobado / rechazado).
- Sus coeficientes se interpretan directamente como "peso" de cada variable — útil
  para una primera explicación, a diferencia de un modelo de caja negra.
- Con relaciones bastante marcadas en los datos (como se vio con `cibil_score`), un
  modelo lineal simple ya captura la mayor parte de la señal sin necesidad de algo
  más complejo.
"""
)

st.subheader("Pipeline de entrenamiento")
n_train = len(resultado.X_train)
n_test = len(resultado.X_test)
st.markdown(
    f"""
1. **Variables de entrada (features):** las 9 numéricas (`no_of_dependents`, `income_annum`,
   `loan_amount`, `loan_term`, `cibil_score`, `residential_assets_value`,
   `commercial_assets_value`, `luxury_assets_value`, `bank_asset_value`) más las 2
   categóricas ya convertidas a 0/1 (`education_graduate`, `self_employed_flag`).
2. **Variable objetivo:** `aprobado` (1 = aprobado, 0 = rechazado).
3. **Split train/test:** {n_train:,} filas para entrenar, {n_test:,} para evaluar (75/25),
   **estratificado** por `aprobado` para que ambos conjuntos mantengan la misma proporción
   de aprobados/rechazados que el dataset completo.
4. **Escalado (`StandardScaler`):** se ajusta *solo* con el train set y se aplica igual al
   test — si se ajustara con todo el dataset, información del test "se filtraría" al
   entrenamiento (data leakage). Acá el escalado es central: hay variables en pesos
   (`income_annum`, en millones) conviviendo con variables 0/1 (`self_employed_flag`) y
   scores acotados (`cibil_score`, 300–900) — sin escalar, la regresión logística les daría
   más peso artificial a las que tienen números más grandes.
5. **Semilla fija (`random_state=42`):** todo el proceso es reproducible — correr el
   script de nuevo da exactamente el mismo modelo.
"""
)

st.subheader("Efecto del escalado: antes vs. después")
st.markdown(
    "Antes de escalar, estas variables numéricas ni siquiera se pueden mirar en el mismo "
    "eje (`income_annum` se mueve en millones, `loan_term` entre 2 y 20). Por eso se "
    "muestran en paneles separados. Después de `StandardScaler`, todas quedan centradas en "
    "0 con desvío estándar 1 — recién ahí tiene sentido compararlas en un mismo eje. "
    "(Se omiten `education_graduate` y `self_employed_flag`: ya son 0/1, escalarlas no "
    "cambia la lectura visual.)"
)

from plotly.subplots import make_subplots  # noqa: E402

COLORES_FEATURES = {
    "no_of_dependents": "#2a78d6",
    "income_annum": "#008300",
    "loan_amount": "#e87ba4",
    "loan_term": "#eda100",
    "cibil_score": "#1baf7a",
    "residential_assets_value": "#eb6834",
    "commercial_assets_value": "#4a3aa7",
    "luxury_assets_value": "#e34948",
    "bank_asset_value": "#2a78d6",
}

col_antes, col_despues = st.columns(2)

with col_antes:
    st.caption("**Antes de escalar** (valores originales, un panel por variable)")
    fig_antes = make_subplots(
        rows=3, cols=3, subplot_titles=[FEATURE_LABELS[f] for f in FEATURES_NUMERICAS]
    )
    for i, feat in enumerate(FEATURES_NUMERICAS):
        fig_antes.add_trace(
            go.Box(
                y=resultado.X_train[feat],
                name=FEATURE_LABELS[feat],
                marker_color=COLORES_FEATURES[feat],
            ),
            row=(i // 3) + 1,
            col=(i % 3) + 1,
        )
    fig_antes.update_layout(
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(t=30, l=10, r=10),
        height=560,
        font=dict(size=10),
    )
    fig_antes.update_yaxes(gridcolor="#e1e0d9")
    fig_antes.update_annotations(font_size=10)
    st.plotly_chart(fig_antes, width="stretch")

with col_despues:
    st.caption("**Después de escalar** (mismo eje para todas — comparables entre sí)")
    X_train_esc = pd.DataFrame(
        resultado.scaler.transform(resultado.X_train), columns=resultado.X_train.columns
    )
    fig_despues = go.Figure()
    for feat in FEATURES_NUMERICAS:
        fig_despues.add_trace(
            go.Box(
                y=X_train_esc[feat],
                name=FEATURE_LABELS[feat],
                marker_color=COLORES_FEATURES[feat],
            )
        )
    fig_despues.add_hline(y=0, line_color=COLOR_BASE, line_width=2)
    fig_despues.update_layout(
        plot_bgcolor="#fcfcfb",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(t=30, l=10, r=10),
        height=560,
        xaxis=dict(tickfont=dict(size=10)),
        yaxis=dict(title="desvíos estándar respecto de la media", gridcolor="#e1e0d9"),
    )
    st.plotly_chart(fig_despues, width="stretch")

st.caption(
    "Cada caja resume la distribución de esa variable en el set de entrenamiento, antes y "
    "después del mismo escalado que después usa el modelo. Las formas relativas no cambian "
    "— el escalado no altera la relación entre los datos, solo el rango en el que se expresan."
)

st.subheader("Resultado en el set de test")
col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Accuracy", f"{resultado.accuracy:.0%}")
    st.caption(
        f"Sobre {n_test:,} casos de test — con esta cantidad de casos, el número ya es "
        "razonablemente estable (no es una muestra de 10 filas)."
    )
with col2:
    reporte_df = pd.DataFrame(resultado.reporte).T.loc[["Rechazado", "Aprobado"]]
    reporte_df = reporte_df[["precision", "recall", "f1-score", "support"]].round(2)
    st.dataframe(reporte_df, width="stretch")

st.subheader("Qué variable pesa más")
coef_df = resultado.coeficientes.rename("coeficiente").reset_index()
coef_df.columns = ["variable", "coeficiente"]
coef_df["etiqueta"] = coef_df["variable"].map(FEATURE_LABELS)
coef_df["color"] = coef_df["coeficiente"].apply(lambda v: COLOR_POSITIVO if v >= 0 else COLOR_NEGATIVO)
coef_df = coef_df.sort_values("coeficiente")

fig_coef = go.Figure(
    go.Bar(
        x=coef_df["coeficiente"],
        y=coef_df["etiqueta"],
        orientation="h",
        marker_color=coef_df["color"],
        text=coef_df["coeficiente"].round(2),
        textposition="outside",
    )
)
fig_coef.update_layout(
    plot_bgcolor="#fcfcfb",
    paper_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(title="Coeficiente (escala estandarizada)", gridcolor="#e1e0d9", zeroline=True, zerolinecolor=COLOR_BASE, zerolinewidth=2),
    yaxis=dict(title=""),
    margin=dict(t=10, l=10),
    showlegend=False,
    height=420,
)
st.plotly_chart(fig_coef, width="stretch")
st.markdown(
    """
- **Azul (positivo):** empuja la predicción hacia "aprobado".
- **Rojo (negativo):** empuja la predicción hacia "rechazado".

`cibil_score` domina claramente por encima de todo lo demás — coherente con el gráfico de
la sección anterior, donde ya se veía que casi separaba las dos clases por sí solo. Con este
dataset, el modelo funciona en gran medida como *"aprobar si el score crediticio supera
cierto umbral"*, y el resto de las variables ajusta en el margen.
"""
)

st.divider()

# ----------------------------------------------------------------------------
st.header("3. Supuestos y limitaciones — leer antes de confiar en la predicción")
st.warning(
    """
- **Es un dataset público de ejemplo (estilo Kaggle), no verificado como registros reales
  de un banco:** sirve para practicar el flujo de trabajo, no para tomar decisiones de
  crédito reales.
- **`cibil_score` domina la predicción:** el modelo se apoya fuertemente en una sola
  variable. Si en un caso real esa variable no estuviera disponible o fuera poco confiable,
  el resto de las variables por sí solas explican mucho menos.
- **Coeficientes con signos contraintuitivos por colinealidad:** `income_annum` da negativo
  y `loan_amount` da positivo — no significa "a mayor ingreso, menos probable la
  aprobación". `income_annum`, `loan_amount` y los activos están correlacionados entre sí,
  y eso puede hacer que la regresión logística les reparta el peso de forma inestable.
  Los coeficientes individuales hay que leerlos con cuidado cuando las variables no son
  independientes entre sí.
- **Sin validación cruzada ni ajuste de hiperparámetros:** un solo split train/test, sin
  búsqueda de hiperparámetros ni comparación contra otros modelos.
- **Predice aprobación, no repago:** que un préstamo haya sido aprobado no dice si la
  persona lo terminó pagando — son variables distintas y este dataset no tiene esa segunda.
""",
    icon="⚠️",
)
