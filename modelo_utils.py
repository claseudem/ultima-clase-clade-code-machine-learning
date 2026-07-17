"""Lógica compartida de datos y modelo, usada tanto por el script de entrenamiento
como por la app de Streamlit, para que ambos trabajen siempre con la misma versión."""

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RUTA_DATOS = "data/loan_approval_dataset.csv"
RUTA_MODELO = "data/modelo_prestamos.joblib"

# Columnas numéricas tal cual vienen en el CSV.
FEATURES_NUMERICAS = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
# Categóricas binarias del CSV, convertidas a 0/1 en cargar_datos().
FEATURES_BINARIAS = ["education_graduate", "self_employed_flag"]
FEATURES = FEATURES_NUMERICAS + FEATURES_BINARIAS
TARGET = "aprobado"
TEST_SIZE = 0.25
SEMILLA = 42

FEATURE_LABELS = {
    "no_of_dependents": "Personas a cargo",
    "income_annum": "Ingreso anual",
    "loan_amount": "Monto del préstamo",
    "loan_term": "Plazo (años)",
    "cibil_score": "Score crediticio (CIBIL)",
    "residential_assets_value": "Activos residenciales",
    "commercial_assets_value": "Activos comerciales",
    "luxury_assets_value": "Activos de lujo",
    "bank_asset_value": "Activos bancarios",
    "education_graduate": "Graduado universitario",
    "self_employed_flag": "Trabajador independiente",
}


@dataclass
class ResultadoEntrenamiento:
    modelo: LogisticRegression
    scaler: StandardScaler
    df: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: pd.Series
    accuracy: float
    reporte: dict
    coeficientes: pd.Series


def cargar_datos(ruta: str = RUTA_DATOS) -> pd.DataFrame:
    df = pd.read_csv(ruta)
    # El CSV original trae espacios en los nombres de columna y en varios valores
    # de texto (" Approved", " Graduate", ...) — hay que limpiarlos antes de usarlos.
    df.columns = df.columns.str.strip()
    columnas_texto = df.select_dtypes(include="object").columns
    df[columnas_texto] = df[columnas_texto].apply(lambda col: col.str.strip())

    df["education_graduate"] = (df["education"] == "Graduate").astype(int)
    df["self_employed_flag"] = (df["self_employed"] == "Yes").astype(int)
    df["aprobado"] = (df["loan_status"] == "Approved").astype(int)
    return df


def entrenar(ruta: str = RUTA_DATOS) -> ResultadoEntrenamiento:
    df = cargar_datos(ruta)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEMILLA, stratify=y
    )

    scaler = StandardScaler()
    X_train_esc = scaler.fit_transform(X_train)
    X_test_esc = scaler.transform(X_test)

    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X_train_esc, y_train)

    y_pred = modelo.predict(X_test_esc)
    accuracy = accuracy_score(y_test, y_pred)
    reporte = classification_report(
        y_test, y_pred, target_names=["Rechazado", "Aprobado"], output_dict=True
    )
    coeficientes = pd.Series(modelo.coef_[0], index=FEATURES)

    return ResultadoEntrenamiento(
        modelo=modelo,
        scaler=scaler,
        df=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        accuracy=accuracy,
        reporte=reporte,
        coeficientes=coeficientes,
    )


def predecir_cliente(resultado: ResultadoEntrenamiento, **valores) -> tuple[int, float]:
    """valores debe traer una clave por cada columna en FEATURES."""
    datos = pd.DataFrame([[valores[f] for f in FEATURES]], columns=FEATURES)
    datos_esc = resultado.scaler.transform(datos)
    pred = int(resultado.modelo.predict(datos_esc)[0])
    proba = float(resultado.modelo.predict_proba(datos_esc)[0][1])
    return pred, proba
