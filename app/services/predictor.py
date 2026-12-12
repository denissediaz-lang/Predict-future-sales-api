"""Predicción de item_cnt_month a partir de filas ya validadas.

El pipeline completo recibe shop_id, item_id y date_block_num y calcula
las variables de historia (lags y precio) desde la historia guardada en el
.pkl. Para aceptar esas variables en la entrada, el pipeline se ejecuta en
dos etapas:

1. Mapper x4 y LagFeatures: construyen todas las variables.
2. Las variables de historia se reemplazan por las del JSON. Un valor null
   queda como NaN y lo imputa el pipeline (mediana del entrenamiento).
3. ColumnTransformer, float32 y modelo final (con recorte a [0, 20]).

Si las variables de historia llegan con los valores calculados desde la
historia, el resultado es idéntico a pipeline.predict.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.core.config import (
    COLUMNAS_ENTRADA,
    COLUMNAS_HISTORIA,
    COLUMNAS_LLAVE,
    ITEM_DESCONOCIDO,
    MES_PRONOSTICO,
    RANGO_PREDICCION,
)
from app.services.modelo import ModeloCargado


@dataclass
class ResultadoFila:
    """Resultado de una fila.

    Attributes:
        prediccion: Unidades estimadas; None si el modelo falló.
        advertencias: Mensajes para el registro.
        error: Motivo del fallo; None si se predijo.
    """

    prediccion: float | None = None
    advertencias: list[str] = field(default_factory=list)
    error: str | None = None


def _imputar_llaves(
    fila: dict, modelo: ModeloCargado, avisos: list[str]
) -> dict:
    """Imputa las llaves nulas y agrega la advertencia correspondiente.

    Args:
        fila: Fila validada.
        modelo: Modelo cargado (para la tienda más frecuente).
        avisos: Lista donde se agregan las advertencias.

    Returns:
        Copia de la fila sin nulos en las llaves.
    """
    fila = dict(fila)
    if fila["date_block_num"] is None:
        fila["date_block_num"] = MES_PRONOSTICO
        avisos.append(
            f"valor imputado: date_block_num null -> {MES_PRONOSTICO}"
        )
    if fila["shop_id"] is None:
        fila["shop_id"] = modelo.tienda_moda
        avisos.append(
            f"valor imputado: shop_id null -> {modelo.tienda_moda} "
            "(tienda más frecuente de la historia)"
        )
    if fila["item_id"] is None:
        fila["item_id"] = ITEM_DESCONOCIDO
        avisos.append(
            "valor imputado: item_id null -> producto desconocido "
            "(el pipeline lo trata como producto nuevo)"
        )
    return fila


def _advertir_valores(
    fila: dict, original: dict, modelo: ModeloCargado, avisos: list[str]
) -> None:
    """Agrega advertencias de IDs no vistos, meses y valores raros.

    Args:
        fila: Fila con las llaves ya imputadas.
        original: Fila tal como llegó (para saber qué venía null).
        modelo: Modelo cargado con los datos de referencia.
        avisos: Lista donde se agregan las advertencias.
    """
    tienda = fila["shop_id"]
    if (tienda not in modelo.tiendas_entrenamiento
            and tienda not in modelo.tiendas_unificadas):
        avisos.append(f"shop_id {tienda} no se vio en el entrenamiento")

    item = fila["item_id"]
    if original["item_id"] is not None:
        if item not in modelo.items_catalogo:
            avisos.append(
                f"item_id {item} no existe en el catálogo de productos"
            )
        elif item not in modelo.items_entrenamiento:
            avisos.append(
                f"item_id {item} no tuvo ventas en el entrenamiento"
            )

    mes = fila["date_block_num"]
    inicio, fin = modelo.meses_historia
    if mes > fin + 1:
        avisos.append(
            f"date_block_num {mes} es posterior a {fin + 1}: la historia "
            f"llega al mes {fin} y los lags calculados valen 0"
        )
    elif mes <= fin:
        avisos.append(
            f"date_block_num {mes} está dentro del periodo de "
            f"entrenamiento ({inicio}-{fin})"
        )

    for columna in COLUMNAS_HISTORIA:
        valor = fila[columna]
        if valor is None:
            avisos.append(
                f"valor imputado: {columna} null -> el pipeline lo imputa "
                "con la mediana del entrenamiento"
            )
            continue
        minimo, maximo = modelo.rangos[columna]
        if not minimo <= valor <= maximo:
            avisos.append(
                f"{columna}={valor} fuera del rango observado en el "
                f"entrenamiento [{minimo:,.2f}, {maximo:,.2f}]"
            )


def predecir(
    modelo: ModeloCargado, filas: list[dict]
) -> list[ResultadoFila]:
    """Predice item_cnt_month para una lista de filas validadas.

    Args:
        modelo: Modelo cargado.
        filas: Filas con todas las columnas de entrada (valores o None).

    Returns:
        Un resultado por fila, en el mismo orden de entrada.
    """
    resultados = [ResultadoFila() for _ in filas]
    imputadas = []
    for fila, resultado in zip(filas, resultados):
        completa = _imputar_llaves(fila, modelo, resultado.advertencias)
        _advertir_valores(completa, fila, modelo, resultado.advertencias)
        imputadas.append(completa)

    datos = pd.DataFrame(imputadas, columns=COLUMNAS_ENTRADA)
    llaves = datos[COLUMNAS_LLAVE].astype("int64")

    # Etapa 1: variables de historia calculadas por el pipeline
    variables = modelo.etapa_historia.transform(llaves)
    # Etapa 2: las variables de historia salen del JSON (null -> NaN)
    for columna in COLUMNAS_HISTORIA:
        variables[columna] = datos[columna].astype("float64").to_numpy()
    # Etapa 3: transformación final y modelo
    matriz = modelo.etapa_final.transform(variables)
    predicciones = np.asarray(modelo.regresor.predict(matriz))

    minimo, maximo = RANGO_PREDICCION
    for valor, resultado in zip(predicciones, resultados):
        valor = float(valor)
        if not math.isfinite(valor):
            resultado.error = (
                "el modelo generó un valor no numérico o infinito"
            )
            continue
        if not minimo <= valor <= maximo:
            resultado.advertencias.append(
                f"predicción {valor:.4f} fuera del rango esperado "
                f"[{minimo:g}, {maximo:g}]"
            )
        resultado.prediccion = valor
    return resultados
