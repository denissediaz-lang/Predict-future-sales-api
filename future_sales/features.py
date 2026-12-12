"""Operadores propios del pipeline de Predict Future Sales.

Copia del módulo ``future_sales/features.py`` del repositorio de
investigación (Proyectos #1 y #2). El archivo ``.pkl`` guarda la ruta de
cada clase (``future_sales.features.X``), por lo que este módulo debe
existir con el mismo nombre para poder cargar el pipeline. La lógica es la
misma que se usó en el entrenamiento; solo se ajustó el formato a PEP 8.

Operadores:
    Mapper: reemplaza o crea columnas a partir de un diccionario.
    HistoriaVentas: contenedor de la historia mensual de ventas.
    LagFeatures: lags y variables de historia sin fuga de información.
    RecortadorCuantiles: recorte de outliers en cuantiles aprendidos.
    log_con_signo, a_float32: funciones para FunctionTransformer.
    recortar_objetivo: recorte a [0, 20] del objetivo y la predicción.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Mapper(BaseEstimator, TransformerMixin):
    """Aplica un diccionario de mapeo a una columna.

    Args:
        variable: Columna de entrada cuyos valores se mapean.
        mapeo: Diccionario valor_original -> valor_nuevo.
        destino: Columna donde se escribe el resultado. Si es None se
            sobrescribe ``variable``.
        conservar_no_mapeados: Si es True, los valores que no están en el
            diccionario se conservan (como ``replace``); si es False quedan
            como NaN (como ``map``).
    """

    def __init__(
        self,
        variable: str,
        mapeo: dict,
        destino: str | None = None,
        conservar_no_mapeados: bool = False,
    ) -> None:
        self.variable = variable
        self.mapeo = mapeo
        self.destino = destino
        self.conservar_no_mapeados = conservar_no_mapeados

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Mapper":
        """No aprende nada: el mapeo es fijo.

        Args:
            X: Datos de entrada.
            y: No se usa.

        Returns:
            El mismo operador.
        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Escribe la columna mapeada.

        Args:
            X: Datos de entrada.

        Returns:
            Copia de ``X`` con la columna destino.
        """
        X = X.copy()  # No modificamos el DataFrame original
        if self.conservar_no_mapeados:
            # Reemplaza solo las llaves del diccionario (conserva el tipo)
            mapeado = X[self.variable].replace(self.mapeo)
        else:
            # NaN si el valor no está en el diccionario
            mapeado = X[self.variable].map(self.mapeo)
        X[self.destino or self.variable] = mapeado
        return X


class HistoriaVentas:
    """Contenedor de la historia mensual de ventas guardada en el pipeline.

    Args:
        tabla: Columnas date_block_num, shop_id, item_id,
            item_category_id, item_cnt_month e ingreso.
    """

    def __init__(self, tabla: pd.DataFrame) -> None:
        self.tabla = tabla

    def __repr__(self) -> str:
        """Representación corta con el número de registros y los meses."""
        meses = self.tabla["date_block_num"]
        return (f"HistoriaVentas({len(self.tabla):,} registros, "
                f"meses {meses.min()}-{meses.max()})")


class LagFeatures(BaseEstimator, TransformerMixin):
    """Agrega lags de ventas y variables de historia sin fuga.

    Para una fila del mes m, todo se calcula con los meses m-1, m-2, ...
    de ``historia``. Un mes anterior sin venta vale 0; un lag que cae antes
    del inicio del dataset queda como NaN.

    Args:
        historia: Historia mensual (HistoriaVentas o DataFrame).
        lags_par: Lags del par tienda-producto.
        lags_item: Lags del producto en todas las tiendas.
        mes_inicio: Primer mes de la historia.
        recorte_par: Rango (mín, máx) para recortar la serie del par.
    """

    def __init__(
        self,
        historia: Any,
        lags_par: tuple = (1, 2, 3),
        lags_item: tuple = (1, 2, 3),
        mes_inicio: int = 0,
        recorte_par: tuple | None = None,
    ) -> None:
        self.historia = historia
        self.lags_par = lags_par
        self.lags_item = lags_item
        self.mes_inicio = mes_inicio
        self.recorte_par = recorte_par

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LagFeatures":
        """Precalcula las series mensuales a partir de la historia.

        Args:
            X: No se usa (la historia viene en el constructor).
            y: No se usa.

        Returns:
            El mismo operador ajustado.
        """
        h = (self.historia.tabla if isinstance(self.historia, HistoriaVentas)
             else self.historia)
        h = h.astype({"date_block_num": "int64", "shop_id": "int64",
                      "item_id": "int64", "item_category_id": "float64"})
        llave = ["date_block_num", "shop_id", "item_id"]
        self.par_ = h.groupby(llave)["item_cnt_month"].sum()
        if self.recorte_par is not None:
            self.par_ = self.par_.clip(*self.recorte_par)
        self.item_ = h.groupby(
            ["date_block_num", "item_id"])["item_cnt_month"].sum()
        self.tienda_ = h.groupby(
            ["date_block_num", "shop_id"])["item_cnt_month"].sum()
        self.categoria_ = h.groupby(
            ["date_block_num", "item_category_id"])["item_cnt_month"].sum()
        self.primera_item_ = h.groupby("item_id")["date_block_num"].min()
        self.primera_par_ = h.groupby(
            ["shop_id", "item_id"])["date_block_num"].min()

        # Precio histórico: ingreso y unidades acumulados hasta el mes m-1
        pos = h[h["item_cnt_month"] > 0]
        acum = (pos.groupby(["item_id", "date_block_num"])
                [["ingreso", "item_cnt_month"]].sum()
                .groupby(level="item_id").cumsum().reset_index())
        acum["precio_hist_item"] = acum["ingreso"] / acum["item_cnt_month"]
        acum["date_block_num"] = acum["date_block_num"] + 1
        self.precio_ = (acum[["item_id", "date_block_num",
                              "precio_hist_item"]]
                        .sort_values("date_block_num"))
        return self

    def _lag(
        self,
        X: pd.DataFrame,
        serie: pd.Series,
        llaves: list[str],
        k: int,
        nombre: str,
    ) -> pd.DataFrame:
        """Une la serie desplazada k meses.

        Args:
            X: Datos de entrada.
            serie: Serie indexada por date_block_num y ``llaves``.
            llaves: Columnas de unión además de date_block_num.
            k: Desplazamiento en meses.
            nombre: Nombre de la columna creada.

        Returns:
            ``X`` con la columna del lag.
        """
        s = serie.rename(nombre).reset_index()
        s["date_block_num"] = s["date_block_num"] + k
        X = X.merge(s, on=["date_block_num", *llaves], how="left")
        sin_historia = X["date_block_num"] - k < self.mes_inicio
        X[nombre] = (X[nombre].fillna(0).where(~sin_historia, np.nan)
                     .astype("float32"))
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Construye las variables de historia y calendario.

        Args:
            X: Columnas shop_id, item_id, date_block_num e
                item_category_id.

        Returns:
            ``X`` con las variables nuevas, en el orden de entrada.
        """
        X = X.copy()
        X = X.astype({"date_block_num": "int64", "shop_id": "int64",
                      "item_id": "int64", "item_category_id": "float64"})
        X["_orden"] = np.arange(len(X))
        for k in self.lags_par:
            X = self._lag(X, self.par_, ["shop_id", "item_id"], k,
                          f"lag_par_{k}")
        for k in self.lags_item:
            X = self._lag(X, self.item_, ["item_id"], k, f"lag_item_{k}")
        X = self._lag(X, self.tienda_, ["shop_id"], 1, "lag_tienda_1")
        X = self._lag(X, self.categoria_, ["item_category_id"], 1,
                      "lag_categoria_1")

        # Precio histórico del producto antes del mes de la fila
        X = X.sort_values("date_block_num")
        X = pd.merge_asof(X, self.precio_, on="date_block_num",
                          by="item_id", direction="backward")

        # Antigüedad y banderas (solo ventas anteriores al mes de la fila)
        primera_item = X["item_id"].map(self.primera_item_)
        primera_item = primera_item.where(
            primera_item < X["date_block_num"])
        X["meses_desde_primera_venta_item"] = (
            X["date_block_num"] - primera_item).astype("float32")
        idx_par = pd.MultiIndex.from_arrays([X["shop_id"], X["item_id"]])
        primera_par = pd.Series(
            self.primera_par_.reindex(idx_par).to_numpy(), index=X.index)
        primera_par = primera_par.where(primera_par < X["date_block_num"])
        X["meses_desde_primera_venta_par"] = (
            X["date_block_num"] - primera_par).astype("float32")
        X["item_nuevo"] = (X["meses_desde_primera_venta_item"].isna()
                           .astype("int8"))
        X["par_nuevo"] = (X["meses_desde_primera_venta_par"].isna()
                          .astype("int8"))

        # Calendario: date_block_num 0 = enero 2013
        X["mes_del_anio"] = (X["date_block_num"] % 12 + 1).astype("int8")
        fechas = pd.to_datetime({"year": 2013 + X["date_block_num"] // 12,
                                 "month": X["mes_del_anio"], "day": 1})
        X["dias_del_mes"] = fechas.dt.days_in_month.astype("int8")
        return (X.sort_values("_orden").drop(columns="_orden")
                .reset_index(drop=True))


class RecortadorCuantiles(BaseEstimator, TransformerMixin):
    """Recorta cada columna entre los cuantiles aprendidos en el fit.

    Args:
        q_inf: Cuantil inferior (None para no recortar abajo).
        q_sup: Cuantil superior (None para no recortar arriba).
    """

    def __init__(
        self, q_inf: float | None = None, q_sup: float | None = 0.999
    ) -> None:
        self.q_inf = q_inf
        self.q_sup = q_sup

    def fit(self, X: Any, y: Any = None) -> "RecortadorCuantiles":
        """Aprende los límites de cada columna.

        Args:
            X: Matriz numérica.
            y: No se usa.

        Returns:
            El mismo operador ajustado.
        """
        X = np.asarray(X, dtype="float64")
        n = X.shape[1]
        self.inf_ = (np.nanquantile(X, self.q_inf, axis=0)
                     if self.q_inf is not None else np.full(n, -np.inf))
        self.sup_ = (np.nanquantile(X, self.q_sup, axis=0)
                     if self.q_sup is not None else np.full(n, np.inf))
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Recorta los valores (los NaN se conservan).

        Args:
            X: Matriz numérica.

        Returns:
            Matriz recortada.
        """
        return np.clip(np.asarray(X, dtype="float64"), self.inf_, self.sup_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Devuelve los mismos nombres de entrada.

        Args:
            input_features: Nombres de las columnas de entrada.

        Returns:
            Arreglo con los nombres.
        """
        return np.asarray(input_features, dtype=object)


def log_con_signo(X: Any) -> np.ndarray:
    """Calcula sign(x) * log(1 + |x|).

    Args:
        X: Matriz numérica.

    Returns:
        Matriz transformada.
    """
    X = np.asarray(X, dtype="float64")
    return np.sign(X) * np.log1p(np.abs(X))


def a_float32(X: Any) -> np.ndarray:
    """Convierte la matriz final a float32.

    Args:
        X: Matriz numérica.

    Returns:
        Matriz en float32.
    """
    return np.asarray(X, dtype="float32")


RECORTE_OBJETIVO = (0, 20)  # Rango de item_cnt_month (regla de Kaggle)


def recortar_objetivo(y: Any) -> np.ndarray:
    """Recorta el objetivo o las predicciones al rango [0, 20].

    Args:
        y: Valores del objetivo o predicciones.

    Returns:
        Valores recortados.
    """
    return np.clip(y, *RECORTE_OBJETIVO)
