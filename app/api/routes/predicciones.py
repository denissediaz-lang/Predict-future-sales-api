"""Rutas de predicción de item_cnt_month."""

import json
from datetime import datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import ValidationError

from app.core.config import DECIMALES, FORMATO_FECHA, MAX_FILAS, MIN_FILAS
from app.core.errores import resumir_errores
from app.core.registro import obtener_logger
from app.schemas.entrada import FilaEntrada
from app.schemas.salida import PrediccionFila, PrediccionLote
from app.services.modelo import ModeloCargado
from app.services.predictor import ResultadoFila, predecir

router = APIRouter(tags=["predicción"])

# Ejemplo de lote para la documentación interactiva (/docs)
EJEMPLO_LOTE = [
    FilaEntrada.model_config["json_schema_extra"]["examples"][0],
    {
        "shop_id": 31,
        "item_id": 20949,
        "date_block_num": 34,
        "lag_par_1": 20.0,
        "lag_par_2": 20.0,
        "lag_par_3": 20.0,
        "lag_item_1": 4078.0,
        "lag_tienda_1": 6112.0,
        "lag_categoria_1": None,
        "precio_hist_item": None,
    },
]


def _modelo(request: Request) -> ModeloCargado:
    """Obtiene el modelo cargado al iniciar el API.

    Args:
        request: Solicitud HTTP.

    Returns:
        Modelo cargado.

    Raises:
        HTTPException: 503 si el modelo no se pudo cargar.
    """
    modelo = getattr(request.app.state, "modelo", None)
    if modelo is None:
        raise HTTPException(
            status_code=503, detail="El modelo no está cargado."
        )
    return modelo


def _registrar(
    uuid: str, ruta: str, entrada: Any, resultado: ResultadoFila | None,
    error: str | None = None,
) -> None:
    """Escribe en logs/api.log la solicitud y sus advertencias.

    Args:
        uuid: Identificador de la solicitud o del par.
        ruta: Endpoint llamado.
        entrada: Fila recibida.
        resultado: Resultado de la predicción (None si la fila es
            inválida).
        error: Motivo del fallo, si lo hubo.
    """
    logger = obtener_logger()
    texto = json.dumps(entrada, ensure_ascii=False, default=str)
    prediccion = resultado.prediccion if resultado else None
    motivo = error or (resultado.error if resultado else None)
    logger.info(
        "uuid=%s | %s | entrada=%s | item_cnt_month=%s | error=%s",
        uuid, ruta, texto, prediccion, motivo,
    )
    if resultado:
        for aviso in resultado.advertencias:
            logger.warning("uuid=%s | advertencia: %s", uuid, aviso)


@router.post(
    "/predict_one_row",
    summary="Predice las ventas mensuales de un par tienda-producto",
    responses={
        422: {"description": "Falta una columna o una numérica trae "
              "texto"},
        500: {"description": "El modelo generó un valor no numérico"},
    },
)
def predict_one_row(fila: FilaEntrada, request: Request) -> PrediccionFila:
    """Predice item_cnt_month de una combinación tienda-producto.

    Args:
        fila: Columnas de entrada (pueden venir en null).
        request: Solicitud HTTP.

    Returns:
        uuid, predicción y fecha y hora de la solicitud.

    Raises:
        HTTPException: 500 si la predicción no es un número finito.
    """
    modelo = _modelo(request)
    uuid = str(uuid4())
    timestamp = datetime.now().strftime(FORMATO_FECHA)
    entrada = fila.model_dump()
    [resultado] = predecir(modelo, [entrada])
    _registrar(uuid, "/predict_one_row", entrada, resultado)
    if resultado.error:
        raise HTTPException(status_code=500, detail=resultado.error)
    return PrediccionFila(
        uuid=uuid,
        item_cnt_month=round(resultado.prediccion, DECIMALES),
        timestamp=timestamp,
    )


@router.post(
    "/predict_multiple_rows",
    summary="Predice las ventas mensuales de 1 a 1,000 pares",
    responses={
        422: {"description": "El cuerpo no es un arreglo, está vacío o "
              "tiene más de 1,000 filas"},
    },
)
def predict_multiple_rows(
    filas: Annotated[
        list[Any],
        Body(
            min_length=MIN_FILAS,
            max_length=MAX_FILAS,
            examples=[EJEMPLO_LOTE],
        ),
    ],
    request: Request,
) -> list[PrediccionLote]:
    """Predice varias combinaciones; una fila inválida no detiene el lote.

    Args:
        filas: Arreglo JSON de filas (sin llave contenedora).
        request: Solicitud HTTP.

    Returns:
        Un resultado por fila, en el mismo orden de la entrada.
    """
    modelo = _modelo(request)
    timestamp = datetime.now().strftime(FORMATO_FECHA)
    uuids = [str(uuid4()) for _ in filas]

    # Validación fila por fila: las inválidas se marcan con su error
    validas: dict[int, dict] = {}
    errores: dict[int, str] = {}
    for i, fila in enumerate(filas):
        try:
            validas[i] = FilaEntrada.model_validate(fila).model_dump()
        except ValidationError as exc:
            errores[i] = resumir_errores(exc.errors())

    resultados: dict[int, ResultadoFila] = {}
    if validas:
        indices = list(validas)
        predichos = predecir(modelo, [validas[i] for i in indices])
        resultados = dict(zip(indices, predichos))

    salida = []
    for i, fila in enumerate(filas):
        resultado = resultados.get(i)
        error = errores.get(i) or (resultado.error if resultado else None)
        prediccion = None
        if resultado and resultado.prediccion is not None:
            prediccion = round(resultado.prediccion, DECIMALES)
        _registrar(uuids[i], "/predict_multiple_rows", fila, resultado,
                   errores.get(i))
        salida.append(
            PrediccionLote(
                uuid=uuids[i],
                item_cnt_month=prediccion,
                timestamp=timestamp,
                error=error,
            )
        )
    return salida
