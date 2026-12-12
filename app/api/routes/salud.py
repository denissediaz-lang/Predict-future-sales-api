"""Ruta de estado del API y del modelo cargado."""

from fastapi import APIRouter, Request, Response

from app.schemas.salida import Salud

router = APIRouter(tags=["estado"])


@router.get(
    "/health",
    summary="Indica si el API está activo y el modelo cargado",
    responses={503: {"description": "El modelo no se pudo cargar"}},
)
def health(request: Request, response: Response) -> Salud:
    """Informa el estado del API y del modelo.

    Args:
        request: Solicitud HTTP.
        response: Respuesta HTTP (para fijar el código 503).

    Returns:
        Estado del API; código 503 si el modelo no se pudo cargar.
    """
    modelo = getattr(request.app.state, "modelo", None)
    if modelo is None:
        response.status_code = 503
        return Salud(status="error", modelo_cargado=False, modelo=None,
                     meses_historia=None)
    inicio, fin = modelo.meses_historia
    return Salud(
        status="ok",
        modelo_cargado=True,
        modelo=modelo.nombre_modelo,
        meses_historia=f"{inicio}-{fin}",
    )
