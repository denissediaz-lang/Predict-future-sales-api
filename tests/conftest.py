"""Fixtures compartidas de las pruebas."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def ruta_log(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Archivo de log temporal para no mezclar las pruebas con logs/.

    Args:
        tmp_path_factory: Fábrica de carpetas temporales de pytest.

    Returns:
        Ruta del archivo de log de las pruebas.
    """
    ruta = tmp_path_factory.mktemp("logs") / "api.log"
    os.environ["LOG_PATH"] = str(ruta)  # Antes de importar la app
    return ruta


@pytest.fixture(scope="session")
def client(ruta_log: Path) -> Iterator[TestClient]:
    """Cliente HTTP con el modelo cargado una sola vez.

    Args:
        ruta_log: Archivo de log temporal.

    Yields:
        Cliente de pruebas de FastAPI.
    """
    from app.core.config import MODEL_PATH
    from app.main import app

    if not MODEL_PATH.exists():
        pytest.skip("Falta models/pipeline_completo.pkl (ver README)")
    with TestClient(app) as cliente:
        yield cliente
