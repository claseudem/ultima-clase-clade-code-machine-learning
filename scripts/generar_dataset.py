"""Genera un dataset sintético de préstamos para practicar clasificación."""

import csv
import random

random.seed(42)

N = 40
FILAS = []

for i in range(1, N + 1):
    ingreso = random.randint(300_000, 2_500_000)  # ingreso mensual en pesos
    deuda = random.randint(0, int(ingreso * 1.5))  # deuda actual
    atrasos_previos = random.choices([0, 1, 2, 3, 4], weights=[45, 25, 15, 10, 5])[0]

    ratio_deuda_ingreso = deuda / ingreso

    # Score de riesgo: a mayor deuda relativa y más atrasos, menor probabilidad de pago
    riesgo = ratio_deuda_ingreso * 0.6 + atrasos_previos * 0.12
    prob_pago = max(0.05, min(0.97, 1 - riesgo))

    pago = 1 if random.random() < prob_pago else 0

    FILAS.append(
        {
            "id_cliente": i,
            "ingreso_mensual": ingreso,
            "deuda_actual": deuda,
            "atrasos_previos": atrasos_previos,
            "pago": pago,
        }
    )

with open("data/prestamos.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FILAS[0].keys())
    writer.writeheader()
    writer.writerows(FILAS)

print(f"Dataset generado con {len(FILAS)} filas -> data/prestamos.csv")
