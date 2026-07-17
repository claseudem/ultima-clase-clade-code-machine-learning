"""Entrena el modelo, imprime sus métricas y lo guarda en data/modelo_prestamos.joblib."""

import sys
from pathlib import Path

import joblib

sys.path.append(str(Path(__file__).resolve().parent.parent))

from modelo_utils import RUTA_MODELO, entrenar, predecir_cliente  # noqa: E402

resultado = entrenar()

print(f"Accuracy en test: {resultado.accuracy:.2f}")
print()
print("Peso de cada variable (coeficientes, escalados):")
print(resultado.coeficientes)

joblib.dump({"modelo": resultado.modelo, "scaler": resultado.scaler}, RUTA_MODELO)
print(f"\nModelo guardado en {RUTA_MODELO}")

if __name__ == "__main__":
    pred, proba = predecir_cliente(
        resultado,
        no_of_dependents=2,
        income_annum=5_000_000,
        loan_amount=15_000_000,
        loan_term=10,
        cibil_score=650,
        residential_assets_value=5_000_000,
        commercial_assets_value=2_000_000,
        luxury_assets_value=8_000_000,
        bank_asset_value=3_000_000,
        education_graduate=1,
        self_employed_flag=0,
    )
    etiqueta = "Aprobado" if pred == 1 else "Rechazado"
    print(f"\nEjemplo de cliente nuevo -> Predicción: {etiqueta} (prob. de aprobación: {proba:.2f})")
