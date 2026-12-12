"""Esquema de entrada: una fila con las columnas que espera el pipeline."""

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _rechazar_texto(valor: Any) -> Any:
    """Rechaza texto y booleanos en una columna numérica.

    Pydantic convierte "3" en 3 por defecto; aquí cualquier texto se
    considera un error, como pide el formato de entrada.

    Args:
        valor: Valor recibido en el JSON.

    Returns:
        El mismo valor si no es texto ni booleano.

    Raises:
        ValueError: Si el valor es texto o booleano.
    """
    if isinstance(valor, (str, bool)):
        raise ValueError("debe ser numérica, no texto")
    return valor


# Entero o null (los decimales como 25.0 se aceptan; 25.5 no)
EnteroNulo = Annotated[int | None, BeforeValidator(_rechazar_texto)]

# Número o null
NumeroNulo = Annotated[float | None, BeforeValidator(_rechazar_texto)]


class FilaEntrada(BaseModel):
    """Una combinación tienda-producto para un mes.

    Todas las columnas son obligatorias, aunque pueden venir en null. Las
    columnas adicionales se ignoran.
    """

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "shop_id": 25,
                    "item_id": 2252,
                    "date_block_num": 34,
                    "lag_par_1": 4.0,
                    "lag_par_2": 3.0,
                    "lag_par_3": 3.0,
                    "lag_item_1": 95.0,
                    "lag_tienda_1": 6247.0,
                    "lag_categoria_1": 4150.0,
                    "precio_hist_item": 505.39,
                }
            ]
        },
    )

    shop_id: EnteroNulo = Field(
        description="ID de la tienda (shops.csv). Null: tienda más "
        "frecuente de la historia."
    )
    item_id: EnteroNulo = Field(
        description="ID del producto (items.csv). Null: producto "
        "desconocido."
    )
    date_block_num: EnteroNulo = Field(
        description="Mes a predecir (0 = enero 2013; 34 = noviembre "
        "2015). Null: 34."
    )
    lag_par_1: NumeroNulo = Field(
        description="Unidades del par tienda-producto en el mes anterior "
        "(recortadas a [0, 20])."
    )
    lag_par_2: NumeroNulo = Field(
        description="Unidades del par tienda-producto hace 2 meses."
    )
    lag_par_3: NumeroNulo = Field(
        description="Unidades del par tienda-producto hace 3 meses."
    )
    lag_item_1: NumeroNulo = Field(
        description="Unidades del producto en todas las tiendas en el mes "
        "anterior."
    )
    lag_tienda_1: NumeroNulo = Field(
        description="Unidades totales de la tienda en el mes anterior."
    )
    lag_categoria_1: NumeroNulo = Field(
        description="Unidades totales de la categoría del producto en el "
        "mes anterior."
    )
    precio_hist_item: NumeroNulo = Field(
        description="Precio promedio histórico del producto (rublos), "
        "ponderado por unidades, hasta el mes anterior."
    )
