import io
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import Response
from sklearn.linear_model import LinearRegression

app = FastAPI(title="API Tiempo de Entrega", description="Regresión lineal: distancia (km) -> tiempo (min)")

# Datos y modelo
df = pd.DataFrame({
    "distancia_km": [2, 4, 6, 8, 10, 12, 14, 16],
    "tiempo_min": [12, 18, 25, 30, 38, 43, 50, 55],
})
X, y = df[["distancia_km"]], df["tiempo_min"]

# Si ya existe modelo.pkl se carga; si no, se entrena y se guarda con joblib
RUTA_MODELO = Path(__file__).with_name("modelo.pkl")
if RUTA_MODELO.exists():
    modelo = joblib.load(RUTA_MODELO)
else:
    modelo = LinearRegression().fit(X, y)
    joblib.dump(modelo, RUTA_MODELO)

m, b, r2 = modelo.coef_[0], modelo.intercept_, modelo.score(X, y)


@app.get("/prediccion")
def prediccion(distancia_km: float = Query(..., gt=0, description="Distancia en km (obligatorio)", examples=[20])):
    """Predice el tiempo de entrega. La distancia es obligatoria."""
    t = modelo.predict(pd.DataFrame({"distancia_km": [distancia_km]}))[0]
    return {"distancia_km": distancia_km, "tiempo_estimado_min": round(t, 2)}


@app.get("/modelo")
def info_modelo():
    """Ecuación de la recta, R² y análisis."""
    return {
        "variable_independiente": "distancia_km",
        "variable_dependiente": "tiempo_min",
        "ecuacion": f"tiempo = {m:.4f} * distancia + {b:.4f}",
        "r2": round(r2, 4),
        "analisis": f"Cada km adicional suma ~{m:.2f} min; la distancia explica el {r2 * 100:.2f}% del tiempo.",
    }


@app.get("/grafico", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def grafico():
    """Diagrama de dispersión con la recta de regresión."""
    fig, ax = plt.subplots()
    ax.scatter(df["distancia_km"], df["tiempo_min"], label="Pedidos")
    ax.plot(df["distancia_km"], modelo.predict(X), color="red", label="Regresión")
    ax.set(xlabel="Distancia (km)", ylabel="Tiempo (min)", title="Distancia vs. tiempo de entrega")
    ax.legend()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return Response(buf.getvalue(), media_type="image/png")