# Predict Future Sales API

API de predicción de las ventas mensuales (`item_cnt_month`) de un producto en una tienda. Expone el pipeline completo del Proyecto #2 (preprocesamiento y modelo XGBoost) del repositorio de investigación [Predict-future-sales](https://github.com/denissediaz-lang/Predict-future-sales).

Proyecto #3 del curso Product Development, Maestría en Business Intelligence y Analytics, Universidad Galileo. 

Equipo: 
Denisse Gabriela Díaz Constanza - 25000924
Cyndi Marjorie Nohemy Raxjal Pirir - 14003771
Bernard Alexander Zúñiga Dávila - 25005389

## Estructura

```
predict_future_sales_api/
├── app/
│   ├── main.py                 <- Crea el API, carga el modelo al iniciar y registra las rutas
│   ├── api/routes/
│   │   ├── salud.py            <- GET /health
│   │   └── predicciones.py     <- POST /predict_one_row y /predict_multiple_rows
│   ├── core/
│   │   ├── config.py           <- Rutas, límites y columnas de entrada
│   │   ├── errores.py          <- Mensajes 422 en español
│   │   └── registro.py         <- Registro en logs/api.log
│   ├── schemas/
│   │   ├── entrada.py          <- Validación de la fila de entrada (Pydantic)
│   │   └── salida.py           <- Formato de las respuestas
│   └── services/
│       ├── modelo.py           <- Carga del .pkl y datos de referencia
│       └── predictor.py        <- Predicción y advertencias
├── future_sales/features.py    <- Operadores propios del pipeline (necesarios para leer el .pkl)
├── models/pipeline_completo.pkl
├── tests/                      <- Pruebas con pytest
├── logs/                       <- api.log (se crea al ejecutar; no se versiona)
├── requirements.txt            <- Dependencias del servicio
└── requirements-dev.txt        <- Pruebas y revisión de estilo
```

## Cómo levantar el API

Requiere Python 3.11. Con conda:

```bash
git clone https://github.com/denissediaz-lang/Predict-future-sales-api.git predict_future_sales_api
conda create -n future_sales_api python=3.11 -y
conda activate future_sales_api
cd predict_future_sales_api
pip install -r requirements.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000
```

La documentación interactiva (Swagger) queda en http://127.0.0.1:8000/docs.

Para correr las pruebas y revisar el estilo (PEP 8, 79 caracteres):

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Archivo del modelo

`models/pipeline_completo.pkl` (23 MB) **se incluye en el repositorio**, así que no hay que descargar nada. Es el archivo que genera el notebook `04_model_training_n_tunning.ipynb` del repositorio de investigación. Si se reentrena el modelo, hay que copiar el archivo nuevo a `models/`. También se puede usar otra ruta con la variable de entorno `MODEL_PATH`.

El `.pkl` guarda la ruta de las clases propias del pipeline (`future_sales.features.Mapper`, `LagFeatures`, etc.). Por eso este repositorio incluye una copia de `future_sales/features.py`, con la misma lógica que el original.

Las versiones de `requirements.txt` son las mismas del entrenamiento: scikit-learn 1.6.1, pandas 3.0.3, numpy 2.4.6, scipy 1.17.1, xgboost 3.2.0, joblib 1.6.0 y pyarrow 26.0.1. pyarrow es necesario porque pandas 3 guarda los textos de la historia con ese motor.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/predict_one_row` | Predice las ventas mensuales de un par tienda-producto |
| `POST` | `/predict_multiple_rows` | Predice las ventas mensuales de 1 a 1,000 pares tienda-producto |
| `GET` | `/health` | Indica que el API está activo y que el modelo se cargó correctamente |

## Formato de entrada

Un objeto JSON plano. Las 10 columnas son **obligatorias**, aunque pueden venir en `null`; las columnas adicionales se ignoran.

### Cómo usa el API el pipeline

El pipeline completo recibe `shop_id`, `item_id` y `date_block_num`. Con la historia de ventas de los meses 0 a 33, que viene guardada dentro del `.pkl`, calcula los lags, el precio histórico, la antigüedad del producto y del par, la categoría, la familia, la ciudad y el calendario.

Para que el equipo de negocio pueda ajustar la historia (por ejemplo, simular otras ventas del mes anterior), el API también recibe las 7 variables de historia que usa el modelo:

- **Si llegan con valor**, reemplazan a las calculadas por el pipeline.
- **Si llegan en `null`**, el pipeline las imputa con la mediana del entrenamiento (su `SimpleImputer`).

Para lograrlo, el API ejecuta el pipeline en dos etapas: primero los Mapper y LagFeatures, luego el ColumnTransformer y el modelo. No se reentrena nada. Si las 7 variables llegan con los valores de la historia, el resultado es idéntico a `pipeline.predict` (lo comprueba la prueba `test_one_row_igual_al_pipeline`).

Las llaves en `null` las imputa el API, porque el pipeline no puede unir la historia sin ellas. Cada imputación queda en el log.

### Columnas

| Columna | Descripción | Tipo | Valores válidos | Si llega `null` |
|---|---|---|---|---|
| `shop_id` | ID de la tienda (`shops.csv`) | entero | 0 a 59. Las tiendas duplicadas 0, 1 y 11 se unifican con 57, 58 y 10 | Tienda con más registros en la historia (31) |
| `item_id` | ID del producto (`items.csv`) | entero | 0 a 22169 | Producto desconocido: el pipeline lo trata como producto nuevo (categoría imputada con la moda, sin historia) |
| `date_block_num` | Mes a predecir: 0 = enero 2013, 33 = octubre 2015 | entero | **34** (noviembre 2015, el mes siguiente a la historia). Con 0 a 33 se predice un mes del entrenamiento; con 35 o más, los lags calculados valen 0 | 34 |
| `lag_par_1` | Unidades vendidas del par tienda-producto en el mes anterior, recortadas a [0, 20] | número | 0 a 20 | Mediana del entrenamiento |
| `lag_par_2` | Unidades del par hace 2 meses, recortadas a [0, 20] | número | 0 a 20 | Mediana del entrenamiento |
| `lag_par_3` | Unidades del par hace 3 meses, recortadas a [0, 20] | número | 0 a 20 | Mediana del entrenamiento |
| `lag_item_1` | Unidades del producto en todas las tiendas en el mes anterior | número | -22 a 12,557 (rango observado; negativo = devoluciones) | Mediana del entrenamiento |
| `lag_tienda_1` | Unidades totales de la tienda en el mes anterior | número | -1 a 16,318 | Mediana del entrenamiento |
| `lag_categoria_1` | Unidades totales de la categoría del producto en el mes anterior | número | -1 a 36,277 | Mediana del entrenamiento |
| `precio_hist_item` | Precio promedio del producto en rublos (ponderado por unidades) en los meses anteriores | número | 4.13 a 50,999 | Mediana del entrenamiento |

Los rangos son los observados en la historia del modelo (meses 0 a 33). Un valor fuera de rango no se rechaza: se advierte en el log.

### Ejemplo

```json
{
  "shop_id": 25, "item_id": 2252, "date_block_num": 34,
  "lag_par_1": 4, "lag_par_2": 3, "lag_par_3": 3,
  "lag_item_1": 95, "lag_tienda_1": 6247, "lag_categoria_1": 4150,
  "precio_hist_item": 505.39
}
```

Estos son los valores reales de la historia de ese par para el mes 34.

## Respuestas

### `POST /predict_one_row` (200)

```json
{
  "uuid": "483530eb-b2ca-46b4-aaf5-3ffbd5531fd6",
  "item_cnt_month": 3.16,
  "timestamp": "2026-12-12 17:45:40"
}
```

La predicción está en unidades y se redondea a 2 decimales. El modelo la recorta a [0, 20], el mismo rango del entrenamiento.

### `POST /predict_multiple_rows` (200)

Recibe un **arreglo JSON** sin llave contenedora, de 1 a 1,000 filas. Devuelve un resultado por fila, en el mismo orden:

- Cada fila tiene su propio `uuid`.
- El `timestamp` es el mismo para todo el lote.
- Una fila inválida no detiene el lote: trae `item_cnt_month: null` y el motivo en `error`.

```json
[
  {"uuid": "…", "item_cnt_month": 3.16, "timestamp": "2026-12-12 17:46:02", "error": null},
  {"uuid": "…", "item_cnt_month": null, "timestamp": "2026-12-12 17:46:02",
   "error": "item_id: debe ser numérica, no texto"}
]
```

### Errores

| Código | Cuándo |
|---|---|
| `422` | Falta una columna obligatoria, o una columna numérica trae texto (incluido `"3"`). En `/predict_multiple_rows`, todo el lote recibe 422 si el cuerpo no es un arreglo, está vacío o tiene más de 1,000 filas. El cuerpo trae `detail` con la columna y la causa |
| `500` | El modelo generó un valor no numérico o infinito. En el lote, esa fila trae el motivo en `error` |
| `503` | El modelo no se pudo cargar al iniciar (`/health` lo informa) |

Ejemplo de `detail`:

```json
{"detail": [{"ubicacion": ["body", "lag_par_2"], "columna": "lag_par_2",
             "causa": "falta la columna obligatoria (puede enviarse como null)"}]}
```

## Ejemplos con curl

```bash
# Estado
curl http://127.0.0.1:8000/health

# Un par
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"shop_id": 25, "item_id": 2252, "date_block_num": 34, "lag_par_1": 4, "lag_par_2": 3, "lag_par_3": 3, "lag_item_1": 95, "lag_tienda_1": 6247, "lag_categoria_1": 4150, "precio_hist_item": 505.39}'

# Varios pares (el segundo deja que el pipeline impute la historia)
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d '[{"shop_id": 25, "item_id": 2252, "date_block_num": 34, "lag_par_1": 4, "lag_par_2": 3, "lag_par_3": 3, "lag_item_1": 95, "lag_tienda_1": 6247, "lag_categoria_1": 4150, "precio_hist_item": 505.39},
       {"shop_id": 31, "item_id": 20949, "date_block_num": 34, "lag_par_1": null, "lag_par_2": null, "lag_par_3": null, "lag_item_1": null, "lag_tienda_1": null, "lag_categoria_1": null, "precio_hist_item": null}]'
```

En PowerShell, use `curl.exe` y guarde el JSON en un archivo (`-d "@fila.json"`) para evitar problemas con las comillas.

## Registro (logs)

Cada solicitud se guarda en `logs/api.log` con su `uuid`, la entrada, la predicción y el error, si lo hubo. Las advertencias van en líneas `WARNING` con el mismo `uuid`:

- **IDs no vistos:** `shop_id` sin ventas en el entrenamiento; `item_id` que no existe en el catálogo o que no tuvo ventas en el entrenamiento.
- **Valores imputados:** llaves imputadas por el API y variables de historia en `null`, que imputa el pipeline.
- **Valores raros:** variables de historia fuera del rango observado en el entrenamiento, y meses distintos de 34.
- **Predicciones fuera del rango esperado:** fuera de [0, 20].

El API no rechaza valores raros: advierte en el log y responde igual. Tampoco valida la coherencia entre columnas (por ejemplo, que `lag_item_1` sea mayor o igual que `lag_par_1`); eso le corresponde a la web app.
