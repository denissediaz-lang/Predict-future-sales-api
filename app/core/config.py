"""Configuración del servicio: rutas, límites y columnas de entrada."""
"""Importando las librerias"""
import os
from pathlib import Path

# Raíz del repositorio (dos niveles arriba de app/core/)
BASE_DIR = Path(__file__).resolve().parents[2]

# Pipeline completo del Proyecto #2 (se puede cambiar con MODEL_PATH)
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", BASE_DIR / "models" / "pipeline_completo.pkl")
)

# Archivo de registro de solicitudes y advertencias
LOG_PATH = Path(os.getenv("LOG_PATH", BASE_DIR / "logs" / "api.log"))

# Límites de /predict_multiple_rows
MIN_FILAS = 1
MAX_FILAS = 1000

# Mes que se pronostica: noviembre 2015 (la historia llega al mes 33)
MES_PRONOSTICO = 34

# Rango esperado de item_cnt_month (el mismo recorte del entrenamiento)
RANGO_PREDICCION = (0.0, 20.0)

# Decimales de la predicción en la respuesta
DECIMALES = 2

# Formato de fecha y hora de las respuestas
FORMATO_FECHA = "%Y-%m-%d %H:%M:%S"

# Llaves de la fila: si llegan null, el API las imputa
COLUMNAS_LLAVE = ["shop_id", "item_id", "date_block_num"]

# Variables de historia: si llegan con valor reemplazan a las calculadas
# desde la historia del pipeline; si llegan null, el pipeline las imputa
COLUMNAS_HISTORIA = [
    "lag_par_1",
    "lag_par_2",
    "lag_par_3",
    "lag_item_1",
    "lag_tienda_1",
    "lag_categoria_1",
    "precio_hist_item",
]

# Todas las columnas obligatorias del JSON de entrada
COLUMNAS_ENTRADA = COLUMNAS_LLAVE + COLUMNAS_HISTORIA

# Código de producto desconocido cuando item_id llega null
ITEM_DESCONOCIDO = -1
