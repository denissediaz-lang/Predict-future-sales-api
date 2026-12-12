"""Registro (logs) de solicitudes y advertencias en logs/api.log."""

import logging
from pathlib import Path

NOMBRE_LOGGER = "predict_future_sales_api"


def configurar_registro(ruta: Path) -> logging.Logger:
    """Configura el logger del API para escribir en un archivo.

    Crea la carpeta del archivo si no existe. Si el logger ya tiene un
    manejador para la misma ruta, no lo duplica (útil con --reload).

    Args:
        ruta: Archivo de registro, por ejemplo logs/api.log.

    Returns:
        Logger configurado.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(NOMBRE_LOGGER)
    logger.setLevel(logging.INFO)
    destino = str(ruta.resolve())
    ya_existe = any(
        isinstance(h, logging.FileHandler) and h.baseFilename == destino
        for h in logger.handlers
    )
    if not ya_existe:
        manejador = logging.FileHandler(ruta, encoding="utf-8")
        manejador.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(manejador)
    return logger


def obtener_logger() -> logging.Logger:
    """Devuelve el logger del API.

    Returns:
        Logger con el nombre del API.
    """
    return logging.getLogger(NOMBRE_LOGGER)
