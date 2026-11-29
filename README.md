<p align="center">
  <img src="docs/logo-fixit-smart.png" alt="FixIt Smart" width="420">
</p>

<p align="center">
  Módulos de inteligencia artificial con TensorFlow para FixIt, la plataforma de servicios técnicos del hogar.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-0B1F33?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/TensorFlow-2.21-1E9E2F?logo=tensorflow&logoColor=white" alt="TensorFlow 2.21">
  <img src="https://img.shields.io/badge/Streamlit-UI-0B1F33?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/estado-en%20desarrollo-1E9E2F" alt="En desarrollo">
</p>

---

## Sobre el proyecto

FixIt Smart es un proyecto académico que demuestra cómo aplicar TensorFlow a distintas funciones de FixIt. Cada función es un módulo independiente y todos comparten la misma interfaz, con navegación entre módulos.

| Módulo | Descripción | Estado |
|---|---|---|
| **01. Clasificador** | Sugiere la especialidad técnica a partir de la descripción de una avería. | Listo |
| **02. Estimador** | Estima el precio de mano de obra según el servicio, la complejidad, la urgencia y la duración. | Listo |
| 03. Fotografías | Clasificación de fotos de averías. | Planificado |
| 04. Satisfacción | Análisis de la satisfacción de los clientes. | Planificado |

Especificaciones: [`docs/especificacion-modulo-01-clasificador.pdf`](docs/especificacion-modulo-01-clasificador.pdf) y [`docs/especificacion-modulo-02-estimador.pdf`](docs/especificacion-modulo-02-estimador.pdf).

## Módulo 01: Clasificador de solicitudes

<p align="center">
  <img src="docs/captura-clasificador.png" alt="Clasificador de solicitudes" width="760">
</p>

El usuario describe un problema del hogar en español y una red neuronal lo asigna a una de cuatro especialidades.

| Categoría | Etiqueta | Ejemplos |
|---|---|---|
| Plomería | `plomeria` | Fugas, tuberías, grifos, pocetas, desagües |
| Electricidad | `electricidad` | Cableado, tomacorrientes, iluminación, breakers |
| Electrodomésticos | `electrodomesticos` | Neveras, lavadoras, cocinas, televisores, cafeteras y otros equipos |
| Reparaciones menores | `reparaciones_menores` | Cerrajería, carpintería, pintura, mantenimiento |

### Modelo

| Capa | Configuración |
|---|---|
| TextVectorization | Vocabulario de 5.000 términos, 40 tokens, sin tildes ni puntuación |
| Embedding | 64 dimensiones |
| GlobalAveragePooling1D | |
| Dense + ReLU | 32 neuronas |
| Dropout | 20% |
| Dense + Softmax | 4 salidas |

Entrenamiento con Adam (tasa 0,001), Sparse Categorical Crossentropy, lotes de 32, hasta 30 épocas con detención temprana y semilla 42.

### Dataset

[`data/solicitudes.csv`](data/solicitudes.csv) tiene 858 solicitudes: 429 escritas a mano con vocabulario venezolano y una variante de cada una con escritura informal y errores ortográficos. Se divide 70/15/15 por grupo, para que una solicitud y su variante nunca queden en particiones distintas. El dataset se amplió con aparatos que faltaban (televisor, equipo de sonido, cafetera, plancha y otros) después de detectar que "El televisor no enciende y se queda en negro" salía como electricidad. Los detalles están en [`data/dataset_info.md`](data/dataset_info.md).

### Resultados

| Conjunto | Solicitudes | Accuracy | F1 macro |
|---|---|---|---|
| Pruebas | 126 | **86,5%** | **0,863** |
| Independiente | 68 | 85,3% | 0,855 |
| Validación | 130 | 86,9% | 0,871 |
| **Meta** | | 80% | 0,75 |

El conjunto independiente ([`data/solicitudes_independientes.csv`](data/solicitudes_independientes.csv)) tiene solicitudes escritas aparte que el modelo nunca ve durante el desarrollo.

**Estabilidad.** Se reentrenó con 9 combinaciones de semilla de partición e inicialización. El accuracy en pruebas fue de 83,3% a 90,5% (media de 87,4%), y todas las combinaciones cumplen las metas. Las solicitudes con aparatos que antes fallaban (televisor, equipo de sonido, cafetera) se clasifican bien en los 9 entrenamientos.

<p align="center">
  <img src="artifacts/classifier/confusion_matrix.png" alt="Matriz de confusión" width="420">
</p>

La mayoría de los errores en pruebas están entre **electricidad** y **reparaciones menores** (9 de 17), en solicitudes de instalación con verbos como "cambiar" o "instalar". De los 17 errores, 8 quedan como poco concluyentes, así que la interfaz pide más detalles en lugar de dar una respuesta equivocada.

### Casos poco concluyentes

Una solicitud es concluyente solo si cumple las dos condiciones:

1. **La puntuación más alta es de 0,60 o más.** La especificación proponía 0,70 como valor provisional, a revisar con los datos de validación. Con el modelo actual, en validación 0,60 responde el 88,5% de las solicitudes con 91,3% de aciertos, y 0,70 responde el 80,0% con 96,2%.
2. **Contiene al menos un término técnico del vocabulario aprendido.** Softmax siempre reparte el 100% entre las cuatro clases, así que una frase como "hola buenas tardes" puede sacar una puntuación alta sin decir nada.

## Módulo 02: Estimador de precios

<p align="center">
  <img src="docs/captura-estimador.png" alt="Estimador de precios" width="760">
</p>

El usuario elige la categoría, el tipo de reparación, la complejidad, la urgencia y la duración aproximada, y un modelo de regresión estima el precio de mano de obra o visita técnica en dólares. El precio siempre sale del modelo: la aplicación no usa tablas de tarifas ni reglas `if/else`.

### Modelo

| Capa | Configuración |
|---|---|
| Inputs | Categoría, tipo de reparación, complejidad y urgencia (texto) y duración en minutos |
| StringLookup | Codificación one-hot de cada entrada de texto, ajustada solo con los datos de entrenamiento |
| Normalization | Duración normalizada, ajustada solo con los datos de entrenamiento |
| Concatenate | Vector de características del servicio |
| Dense + ReLU | 64 neuronas |
| Dense + ReLU | 32 neuronas |
| Dense lineal | 1 salida: `precio_usd` |

Entrenamiento con Adam (tasa 0,001), pérdida MAE, lotes de 32, hasta 100 épocas con detención temprana (paciencia 10) y semilla 42. Es la configuración exacta de la especificación.

### Dataset

[`data/precios.csv`](data/precios.csv) tiene 1.200 servicios simulados, 300 por categoría, sobre 24 tipos de reparación. Los precios salen de una regla de mercado documentada: tarifa de visita, más una tarifa por hora que crece de forma sublineal con la duración, con recargos por complejidad alta y urgencia. Una reparación menor típica cuesta entre $12 y $54, y la mediana general es $39,50. Los supuestos, la calibración y la elección del tamaño están en [`data/precios_info.md`](data/precios_info.md).

### Resultados

| Conjunto | Servicios | MAE | RMSE | R² |
|---|---|---|---|---|
| Pruebas | 184 | **$1,77** | $2,43 | 0,982 |
| Validación | 176 | $1,90 | $2,51 | 0,977 |
| Referencia: mediana de entrenamiento | 184 | $14,64 | | |
| **Meta** | | ≤ $8 y menor que la referencia | | |

Además se comparó el modelo contra la regla de precios, sin ruido, en las **3.750 combinaciones** que permite el formulario. El error medio es de $0,94 y solo el 0,4% de las combinaciones supera el 15% de error. Ninguna predicción es negativa ni inválida. Las pruebas también comprueban, en los 24 tipos, que urgente cuesta más que normal, que alta complejidad cuesta más que baja y que un trabajo más largo cuesta más.

<p align="center">
  <img src="artifacts/estimator/real_vs_predicho.png" alt="Real vs. predicho" width="420">
</p>

### Validación de entradas

- La duración se elige en una lista con valores como "45 min" o "1 h 30 min", limitada al rango admitido del trabajo elegido. Así no se puede pedir un valor fuera del dominio de entrenamiento.
- El backend vuelve a validar todo: si llegara una entrada fuera de rango, la rechaza con un aviso en lugar de inventar un precio.
- Si el modelo no está disponible o devuelve un valor negativo o no finito, la interfaz lo avisa y no muestra ningún precio (RF-09).

### Integración con el clasificador

Cuando el clasificador da un resultado concluyente, aparece el botón "Estimar el precio de este servicio". Al pulsarlo, se abre el estimador con la categoría precargada, que el usuario puede cambiar (RF-08).

## Interfaz

La interfaz está hecha con Streamlit siguiendo las referencias de diseño ([clasificador](docs/interfaz-referencia-clasificador.png) y [estimador](docs/interfaz-referencia-estimador.png)), con la identidad visual de FixIt y un efecto de vidrio. Se adapta a computadora, tablet y móvil.

- **Navegación:** la barra superior cambia de módulo sin recargar la página y la línea verde se desliza al nuevo módulo.
- **Ejemplos:** cada módulo muestra un resultado de ejemplo calculado en vivo, que cambia en cada visita y con cada nueva consulta.
- **Animaciones:** el precio cuenta desde cero hasta el valor final y las barras de puntuación crecen al aparecer. Todas las animaciones se desactivan si el sistema pide reducir el movimiento.
- **Rendimiento:** la inferencia se compila como grafo de TensorFlow una sola vez y los objetos del modelo se excluyen de la recolección de basura. Cada consulta responde en unos 100 ms.

## Estructura

```
app/                        Interfaz Streamlit
  main.py                   Configuración, barra superior y navegación
  components.py             HTML compartido: barra, tarjetas, barras y precio
  views/classifier.py       Página del Módulo 01
  views/estimator.py        Página del Módulo 02
  assets/styles.css         Estilos
  assets/runtime.js         Línea verde deslizante y contador del precio
  static/                   Logo y favicon
.streamlit/config.toml      Tema y ajustes del servidor
fixit/                      Paquete Python (backend)
  categories.py             Categorías compartidas
  classifier/               Módulo 01: datos, modelo, entrenamiento, evaluación e inferencia
  estimator/                Módulo 02: catálogo, datos, modelo, entrenamiento, evaluación e inferencia
data/                       Datasets y su documentación
scripts/                    Generación de los datasets
artifacts/classifier/       Modelo, etiquetas, métricas y gráficos del Módulo 01
artifacts/estimator/        Modelo, métricas y gráficos del Módulo 02
tests/                      Pruebas
docs/                       Especificaciones, logo, referencias y capturas
```

Cada módulo nuevo se agrega como un subpaquete de `fixit/`, una página en `app/views/` y su propia carpeta en `artifacts/`.

## Instalación

Requiere Python 3.13. No hace falta GPU.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Uso

```powershell
# Abrir la interfaz (los modelos entrenados ya están incluidos)
.\.venv\Scripts\python.exe -m streamlit run app/main.py

# Regenerar los datasets (opcional)
.\.venv\Scripts\python.exe scripts/build_dataset.py
.\.venv\Scripts\python.exe scripts/build_price_dataset.py

# Entrenar y evaluar
.\.venv\Scripts\python.exe -m fixit.classifier.train
.\.venv\Scripts\python.exe -m fixit.classifier.evaluate
.\.venv\Scripts\python.exe -m fixit.estimator.train
.\.venv\Scripts\python.exe -m fixit.estimator.evaluate

# Ejecutar las pruebas
.\.venv\Scripts\python.exe -m pytest
```

Al entrenar se guarda `training_info.json` con la huella SHA-256 del dataset. Si el dataset cambia después de entrenar, `evaluate` se niega a correr: la partición sería otra, el conjunto de pruebas incluiría datos ya vistos y las métricas saldrían infladas.

Para usar los modelos desde Python:

```python
from fixit.classifier.predict import Classifier
from fixit.estimator.predict import PriceEstimator, ServiceRequest

prediction = Classifier.load().predict("Mi lavadora enciende, pero no centrifuga.")
prediction.category       # "electrodomesticos"
prediction.is_conclusive  # True

estimate = PriceEstimator.load().estimate(ServiceRequest("plomeria", "fuga", "media", "normal", 60))
estimate.amount_usd       # unos 32 USD
```

## Alcance

Este repositorio no incluye cuentas de usuario, contratación de técnicos, pagos, geolocalización ni una aplicación móvil nativa. Las clasificaciones son orientativas, no un diagnóstico definitivo, y los precios son estimaciones de mano de obra con datos simulados, no cotizaciones comerciales.
