"""Mensajes de validación en español para las respuestas 422."""

from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Traducción de los tipos de error de Pydantic más comunes
MENSAJES = {
    "missing": "falta la columna obligatoria (puede enviarse como null)",
    "int_parsing": "debe ser un número entero, no texto",
    "int_from_float": "debe ser un número entero (sin decimales)",
    "int_type": "debe ser un número entero",
    "float_parsing": "debe ser numérica, no texto",
    "float_type": "debe ser numérica",
    "finite_number": "debe ser un número finito",
    "list_type": "el cuerpo debe ser un arreglo JSON de filas",
    "too_short": "el arreglo debe tener al menos 1 fila",
    "too_long": "el arreglo admite como máximo 1,000 filas",
    "model_attributes_type": "la fila debe ser un objeto JSON",
    "dict_type": "la fila debe ser un objeto JSON",
    "json_invalid": "el cuerpo no es un JSON válido",
}


def traducir_errores(errores: list[dict[str, Any]]) -> list[dict]:
    """Convierte los errores de Pydantic en mensajes en español.

    Args:
        errores: Lista de errores de Pydantic (``exc.errors()``).

    Returns:
        Lista de diccionarios con la ubicación, la columna y la causa.
    """
    salida = []
    for error in errores:
        ubicacion = [str(p) for p in error.get("loc", ())]
        columna = next(
            (p for p in reversed(ubicacion)
             if not p.isdigit() and p != "body"),
            None,
        )
        tipo = error.get("type", "")
        if tipo == "value_error":
            # Mensaje propio de los validadores (por ejemplo, texto)
            causa = str(error.get("msg", "")).removeprefix("Value error, ")
        else:
            causa = MENSAJES.get(tipo, error.get("msg", "valor inválido"))
        salida.append(
            {"ubicacion": ubicacion, "columna": columna, "causa": causa}
        )
    return salida


def resumir_errores(errores: list[dict[str, Any]]) -> str:
    """Resume en una línea los errores de una fila.

    Args:
        errores: Lista de errores de Pydantic de una fila.

    Returns:
        Texto con cada columna y su causa, separados por punto y coma.
    """
    partes = []
    for error in traducir_errores(errores):
        if error["columna"]:
            partes.append(f"{error['columna']}: {error['causa']}")
        else:
            partes.append(error["causa"])
    return "; ".join(partes)


async def manejar_validacion(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa del error en español.

    Args:
        request: Solicitud HTTP.
        exc: Error de validación de FastAPI.

    Returns:
        Respuesta 422 con la llave ``detail``.
    """
    return JSONResponse(
        status_code=422,
        content={"detail": traducir_errores(list(exc.errors()))},
    )
