"""Punto de entrada: crea el API, carga el modelo y registra las rutas."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from app.api.routes import predicciones, salud
from app.core.config import LOG_PATH, MODEL_PATH
from app.core.errores import manejar_validacion
from app.core.registro import configurar_registro
from app.services.modelo import cargar_modelo


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline completo una sola vez al iniciar el API.

    Args:
        app: Aplicación FastAPI.

    Yields:
        Control al servidor mientras el API está activo.
    """
    logger = configurar_registro(LOG_PATH)
    try:
        app.state.modelo = cargar_modelo(MODEL_PATH)
        logger.info("Modelo cargado desde %s", MODEL_PATH.name)
    except Exception:  # El API arranca y /health informa el fallo
        app.state.modelo = None
        logger.exception("No se pudo cargar el modelo")
    yield


app = FastAPI(
    title="Predict Future Sales API",
    description=(
        "Predice las ventas mensuales (item_cnt_month) de un producto en "
        "una tienda con el pipeline completo del Proyecto #2."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_exception_handler(RequestValidationError, manejar_validacion)
app.include_router(salud.router)
app.include_router(predicciones.router)
