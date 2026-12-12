"""Esquemas de salida: predicciones y estado del servicio."""

from pydantic import BaseModel, Field


class PrediccionFila(BaseModel):
    """Respuesta de /predict_one_row."""

    uuid: str = Field(description="Identificador único de la solicitud.")
    item_cnt_month: float = Field(
        description="Unidades estimadas del par en el mes."
    )
    timestamp: str = Field(
        description="Fecha y hora de la solicitud (YYYY-MM-DD HH:MM:SS)."
    )


class PrediccionLote(BaseModel):
    """Resultado de un par en /predict_multiple_rows."""

    uuid: str = Field(description="Identificador único del par.")
    item_cnt_month: float | None = Field(
        description="Unidades estimadas; null si la fila es inválida."
    )
    timestamp: str = Field(
        description="Fecha y hora del lote (igual para todas las filas)."
    )
    error: str | None = Field(
        description="Motivo del fallo de la fila; null si se predijo."
    )


class Salud(BaseModel):
    """Respuesta de /health."""

    status: str = Field(description="Estado del API.")
    modelo_cargado: bool = Field(
        description="True si el pipeline se cargó correctamente."
    )
    modelo: str | None = Field(description="Algoritmo del modelo final.")
    meses_historia: str | None = Field(
        description="Meses de la historia guardada en el pipeline."
    )
