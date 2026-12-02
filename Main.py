import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

app = FastAPI(
    title="API Tiempo de Entrega de Pedidos",
    description=(
        "Estima el tiempo de entrega (minutos) según la distancia recorrida (km) "
        "usando regresión lineal simple.\n\n"
        "- **Variable independiente (X):** distancia en km\n"
        "- **Variable dependiente (y):** tiempo de entrega en minutos"
    ),
    version="1.0.0",
)

# ---------- Datos (Actividad 2) ----------
df = pd.DataFrame(
    {
        "pedido": [1, 2, 3, 4, 5, 6, 7, 8],
        "distancia_km": [2, 4, 6, 8, 10, 12, 14, 16],
        "tiempo_min": [12, 18, 25, 30, 38, 43, 50, 55],
    }
)

modelo = LinearRegression()


def entrenar() -> dict:
    X = df[["distancia_km"]]
    y = df["tiempo_min"]
    modelo.fit(X, y)
    return {
        "pendiente": float(modelo.coef_[0]),
        "intercepto": float(modelo.intercept_),
        "r2": float(r2_score(y, modelo.predict(X))),
    }


entrenar()  # el modelo queda entrenado al iniciar la API


# ---------- Esquemas ----------
class Pedido(BaseModel):
    pedido: int
    distancia_km: float
    tiempo_min: float


class Variables(BaseModel):
    variable_independiente: str
    variable_dependiente: str


class Ecuacion(BaseModel):
    pendiente: float
    intercepto: float
    ecuacion: str


class Evaluacion(BaseModel):
    r2: float
    interpretacion: str


class PrediccionIn(BaseModel):
    distancia_km: float = Field(..., gt=0, examples=[20], description="Distancia del pedido en km")


class PrediccionOut(BaseModel):
    distancia_km: float
    tiempo_estimado_min: float


# ---------- Endpoints ----------
@app.get("/variables", response_model=Variables, tags=["1. Variables"])
def variables():
    """Actividad 1: identifica la variable independiente y la dependiente."""
    return Variables(variable_independiente="distancia_km", variable_dependiente="tiempo_min")


@app.get("/datos", response_model=list[Pedido], tags=["2. Datos"])
def obtener_datos():
    """Actividad 2: devuelve el DataFrame de Pandas con los 8 pedidos."""
    return df.to_dict(orient="records")


@app.get("/grafico", tags=["3. Gráfico"], response_class=Response,
         responses={200: {"content": {"image/png": {}}}})
def grafico(con_recta: bool = False):
    """Actividad 3: diagrama de dispersión (PNG). Con `con_recta=true` añade la recta de regresión."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["distancia_km"], df["tiempo_min"], color="tab:blue", label="Pedidos")
    if con_recta:
        ax.plot(df["distancia_km"], modelo.predict(df[["distancia_km"]]),
                color="tab:red", label="Regresión lineal")
    ax.set_xlabel("Distancia (km)")
    ax.set_ylabel("Tiempo de entrega (min)")
    ax.set_title("Distancia vs. tiempo de entrega")
    ax.grid(alpha=0.3)
    ax.legend()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/modelo/entrenar", response_model=Evaluacion, tags=["4. Modelo"])
def entrenar_modelo():
    """Actividad 4: (re)entrena el modelo de regresión lineal y devuelve su R²."""
    r = entrenar()
    return Evaluacion(r2=r["r2"], interpretacion=_interpretar(r["r2"]))


@app.get("/modelo/ecuacion", response_model=Ecuacion, tags=["5. Ecuación"])
def ecuacion():
    """Actividad 5: ecuación de la recta  y = m·x + b."""
    m, b = float(modelo.coef_[0]), float(modelo.intercept_)
    signo = "+" if b >= 0 else "-"
    return Ecuacion(pendiente=m, intercepto=b, ecuacion=f"tiempo = {m:.4f} * distancia {signo} {abs(b):.4f}")


@app.get("/modelo/evaluacion", response_model=Evaluacion, tags=["6. Evaluación"])
def evaluacion():
    """Actividad 6: coeficiente de determinación R²."""
    r2 = float(r2_score(df["tiempo_min"], modelo.predict(df[["distancia_km"]])))
    return Evaluacion(r2=r2, interpretacion=_interpretar(r2))


@app.post("/prediccion", response_model=PrediccionOut, tags=["7. Predicción"])
def predecir(entrada: PrediccionIn):
    """Actividad 7: predice el tiempo de entrega para una distancia (ej. 20 km)."""
    try:
        t = float(modelo.predict(pd.DataFrame({"distancia_km": [entrada.distancia_km]}))[0])
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(e))
    return PrediccionOut(distancia_km=entrada.distancia_km, tiempo_estimado_min=round(t, 2))


@app.get("/analisis", tags=["Análisis"])
def analisis():
    """Pregunta de análisis: ¿cómo influye la distancia en el tiempo de entrega?"""
    m = float(modelo.coef_[0])
    b = float(modelo.intercept_)
    r2 = float(r2_score(df["tiempo_min"], modelo.predict(df[["distancia_km"]])))
    return {
        "respuesta": (
            f"Existe una relación lineal positiva y muy fuerte: por cada kilómetro adicional, "
            f"el tiempo de entrega aumenta en promedio {m:.2f} minutos. El intercepto ({b:.2f} min) "
            f"representa el tiempo base (preparación, despacho). Con R² = {r2:.4f}, la distancia "
            f"explica casi toda la variación del tiempo de entrega en estos datos."
        )
    }


def _interpretar(r2: float) -> str:
    return f"La distancia explica el {r2 * 100:.2f}% de la variabilidad del tiempo de entrega."