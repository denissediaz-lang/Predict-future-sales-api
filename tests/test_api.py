"""Pruebas de los endpoints del API."""

import re
import uuid as uuid_lib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Par del ejemplo con sus valores reales de la historia (mes 33 hacia
# atrás); con estos valores el resultado es igual a pipeline.predict
FILA = {
    "shop_id": 25,
    "item_id": 2252,
    "date_block_num": 34,
    "lag_par_1": 4.0,
    "lag_par_2": 3.0,
    "lag_par_3": 3.0,
    "lag_item_1": 95.0,
    "lag_tienda_1": 6247.0,
    "lag_categoria_1": 4150.0,
    "precio_hist_item": 505.39264,
}
FORMATO = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def _nulos() -> dict:
    """Fila con todas las columnas en null."""
    return {columna: None for columna in FILA}


def test_health(client: TestClient) -> None:
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["status"] == "ok"
    assert cuerpo["modelo_cargado"] is True
    assert cuerpo["meses_historia"] == "0-33"


def test_one_row_formato(client: TestClient) -> None:
    respuesta = client.post("/predict_one_row", json=FILA)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    uuid_lib.UUID(cuerpo["uuid"])  # Falla si no es un UUID válido
    assert FORMATO.match(cuerpo["timestamp"])
    datetime.strptime(cuerpo["timestamp"], "%Y-%m-%d %H:%M:%S")


def test_one_row_igual_al_pipeline(client: TestClient) -> None:
    modelo = client.app.state.modelo
    llaves = pd.DataFrame([{k: FILA[k] for k in
                            ("shop_id", "item_id", "date_block_num")}])
    esperado = float(modelo.pipeline.predict(llaves)[0])
    respuesta = client.post("/predict_one_row", json=FILA).json()
    assert respuesta["item_cnt_month"] == pytest.approx(esperado, abs=0.01)


def test_columnas_adicionales_se_ignoran(client: TestClient) -> None:
    fila = {**FILA, "ID": 7, "comentario": "texto"}
    assert client.post("/predict_one_row", json=fila).status_code == 200


def test_nulos_se_imputan(client: TestClient, ruta_log: Path) -> None:
    respuesta = client.post("/predict_one_row", json=_nulos())
    assert respuesta.status_code == 200
    valor = respuesta.json()["item_cnt_month"]
    assert 0 <= valor <= 20
    log = ruta_log.read_text(encoding="utf-8")
    assert respuesta.json()["uuid"] in log
    assert "valor imputado: date_block_num null" in log
    assert "valor imputado: shop_id null" in log
    assert "valor imputado: item_id null" in log


def test_falta_columna_422(client: TestClient) -> None:
    fila = {k: v for k, v in FILA.items() if k != "lag_par_2"}
    respuesta = client.post("/predict_one_row", json=fila)
    assert respuesta.status_code == 422
    detalle = respuesta.json()["detail"]
    assert detalle[0]["columna"] == "lag_par_2"
    assert "falta la columna" in detalle[0]["causa"]


@pytest.mark.parametrize("texto", ["abc", "3"])
def test_texto_en_numerica_422(client: TestClient, texto: str) -> None:
    respuesta = client.post("/predict_one_row",
                            json={**FILA, "shop_id": texto})
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["columna"] == "shop_id"


def test_valores_raros_advierten(
    client: TestClient, ruta_log: Path
) -> None:
    fila = {**FILA, "shop_id": 99, "item_id": 999999,
            "date_block_num": 40, "lag_par_1": 50.0}
    respuesta = client.post("/predict_one_row", json=fila)
    assert respuesta.status_code == 200  # No se rechaza
    uuid = respuesta.json()["uuid"]
    avisos = [linea for linea in
              ruta_log.read_text(encoding="utf-8").splitlines()
              if uuid in linea and "advertencia" in linea]
    texto = " ".join(avisos)
    assert "shop_id 99 no se vio" in texto
    assert "item_id 999999 no existe en el catálogo" in texto
    assert "date_block_num 40 es posterior" in texto
    assert "lag_par_1=50.0 fuera del rango" in texto


def test_prediccion_no_finita_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    regresor = client.app.state.modelo.regresor
    monkeypatch.setattr(regresor, "predict",
                        lambda X: np.full(len(X), np.nan))
    respuesta = client.post("/predict_one_row", json=FILA)
    assert respuesta.status_code == 500
    assert "no numérico" in respuesta.json()["detail"]


def test_lote_orden_y_fila_invalida(client: TestClient) -> None:
    filas = [
        FILA,
        {**FILA, "item_id": "abc"},  # Inválida: texto
        {k: v for k, v in FILA.items() if k != "shop_id"},  # Falta
        {**FILA, "shop_id": 31, "item_id": 20949},
    ]
    respuesta = client.post("/predict_multiple_rows", json=filas)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert len(cuerpo) == 4
    assert cuerpo[0]["error"] is None and cuerpo[3]["error"] is None
    assert cuerpo[1]["item_cnt_month"] is None
    assert "item_id" in cuerpo[1]["error"]
    assert cuerpo[2]["item_cnt_month"] is None
    assert "shop_id" in cuerpo[2]["error"]
    assert len({fila["timestamp"] for fila in cuerpo}) == 1
    assert len({fila["uuid"] for fila in cuerpo}) == 4
    individual = client.post("/predict_one_row", json=FILA).json()
    assert cuerpo[0]["item_cnt_month"] == individual["item_cnt_month"]


@pytest.mark.parametrize(
    "cuerpo",
    [FILA, [], [FILA] * 1001],
    ids=["no_es_arreglo", "vacio", "mas_de_1000"],
)
def test_lote_invalido_422(client: TestClient, cuerpo: object) -> None:
    respuesta = client.post("/predict_multiple_rows", json=cuerpo)
    assert respuesta.status_code == 422
    assert "detail" in respuesta.json()


def test_lote_de_1000(client: TestClient) -> None:
    respuesta = client.post("/predict_multiple_rows", json=[FILA] * 1000)
    assert respuesta.status_code == 200
    assert len(respuesta.json()) == 1000
