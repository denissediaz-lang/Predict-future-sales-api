"""Carga del pipeline completo y de la información de referencia."""

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

import future_sales.features  # noqa: F401  (clases que usa el .pkl)

# Índice del paso de lags dentro del preprocesamiento: los pasos 0 a 4
# (Mapper x4 y LagFeatures) construyen las variables de historia y los
# pasos 5 en adelante (ColumnTransformer y float32) las transforman
FIN_ETAPA_HISTORIA = 5


@dataclass(frozen=True)
class ModeloCargado:
    """Pipeline cargado y datos de referencia para las advertencias.

    Attributes:
        pipeline: Pipeline completo (preprocesamiento y modelo).
        etapa_historia: Mapper x4 y LagFeatures.
        etapa_final: ColumnTransformer y conversión a float32.
        regresor: Último paso (modelo con recorte a [0, 20]).
        nombre_modelo: Nombre del modelo final.
        meses_historia: Primer y último mes de la historia guardada.
        tienda_moda: Tienda con más registros en la historia.
        tiendas_entrenamiento: Tiendas con ventas en la historia.
        tiendas_unificadas: Tiendas duplicadas que el pipeline unifica.
        items_catalogo: Productos del catálogo (items.csv).
        items_entrenamiento: Productos con ventas en la historia.
        rangos: Rango observado (mín, máx) de cada variable de historia.
    """

    pipeline: Pipeline
    etapa_historia: Pipeline
    etapa_final: Pipeline
    regresor: object
    nombre_modelo: str
    meses_historia: tuple[int, int]
    tienda_moda: int
    tiendas_entrenamiento: frozenset[int]
    tiendas_unificadas: dict[int, int]
    items_catalogo: frozenset[int]
    items_entrenamiento: frozenset[int]
    rangos: dict[str, tuple[float, float]]


def _rango(serie: object) -> tuple[float, float]:
    """Devuelve el mínimo y el máximo de una serie de pandas.

    Args:
        serie: Serie numérica.

    Returns:
        Tupla (mínimo, máximo) como float de Python.
    """
    return float(serie.min()), float(serie.max())


def cargar_modelo(ruta: Path) -> ModeloCargado:
    """Lee el pipeline completo y prepara la información de referencia.

    Args:
        ruta: Archivo .pkl del pipeline completo.

    Returns:
        Modelo cargado con sus datos de referencia.

    Raises:
        FileNotFoundError: Si el archivo del modelo no existe.
    """
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Copia models/pipeline_completo.pkl del "
            "repositorio de investigación (ver README)."
        )
    pipeline = joblib.load(ruta)
    pre = pipeline.named_steps["preprocesamiento"]
    lags = pre.named_steps["lags"]
    historia = lags.historia.tabla
    regresor = pipeline.named_steps["modelo"]
    rangos = {
        "lag_par_1": _rango(lags.par_),
        "lag_par_2": _rango(lags.par_),
        "lag_par_3": _rango(lags.par_),
        "lag_item_1": _rango(lags.item_),
        "lag_tienda_1": _rango(lags.tienda_),
        "lag_categoria_1": _rango(lags.categoria_),
        "precio_hist_item": _rango(lags.precio_["precio_hist_item"]),
    }
    return ModeloCargado(
        pipeline=pipeline,
        etapa_historia=pre[:FIN_ETAPA_HISTORIA],
        etapa_final=pre[FIN_ETAPA_HISTORIA:],
        regresor=regresor,
        nombre_modelo=type(regresor.regressor_).__name__,
        meses_historia=(
            int(historia["date_block_num"].min()),
            int(historia["date_block_num"].max()),
        ),
        tienda_moda=int(historia["shop_id"].mode().iloc[0]),
        tiendas_entrenamiento=frozenset(
            int(t) for t in historia["shop_id"].unique()
        ),
        tiendas_unificadas={
            int(k): int(v)
            for k, v in pre.named_steps["unificar_tiendas"].mapeo.items()
        },
        items_catalogo=frozenset(
            int(i) for i in pre.named_steps["mapear_categoria"].mapeo
        ),
        items_entrenamiento=frozenset(
            int(i) for i in historia["item_id"].unique()
        ),
        rangos=rangos,
    )
