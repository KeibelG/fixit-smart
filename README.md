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

FixIt Smart es un proyecto académico que demuestra cómo aplicar TensorFlow a distintas funciones de FixIt. Cada función se desarrolla como un módulo independiente y todos comparten la misma interfaz.

| Módulo | Descripción | Estado |
|---|---|---|
| **01. Clasificador** | Sugiere la especialidad técnica a partir de la descripción de una avería. | En desarrollo |
| 02. Estimador | Estimación de precios del servicio. | Planificado |
| 03. Fotografías | Clasificación de fotos de averías. | Planificado |
| 04. Satisfacción | Análisis de la satisfacción de los clientes. | Planificado |

La especificación completa del módulo 01 está en [`docs/especificacion-tecnica.pdf`](docs/especificacion-tecnica.pdf).

## Módulo 01: Clasificador de solicitudes

El usuario describe un problema del hogar en español y una red neuronal lo asigna a una de cuatro especialidades.

| Categoría | Etiqueta | Ejemplos |
|---|---|---|
| Plomería | `plomeria` | Fugas, tuberías, grifos, inodoros, desagües |
| Electricidad | `electricidad` | Cableado, tomacorrientes, iluminación, interruptores |
| Electrodomésticos | `electrodomesticos` | Neveras, lavadoras, cocinas |
| Reparaciones menores | `reparaciones_menores` | Cerrajería, carpintería, pintura, mantenimiento |

### Flujo

```
Descripción en español  ->  Normalización y tokenización  ->  Inferencia TensorFlow  ->  Especialidad + puntuaciones
```

Si la puntuación más alta queda por debajo de **0,70**, la interfaz pide más detalles en lugar de dar una clasificación definitiva.

### Modelo

| Capa | Configuración |
|---|---|
| TextVectorization | Vocabulario de 5.000 términos, 40 tokens por solicitud |
| Embedding | 64 dimensiones |
| GlobalAveragePooling1D | |
| Dense + ReLU | 32 neuronas |
| Dropout | 20% |
| Dense + Softmax | 4 salidas |

Entrenamiento con Adam (tasa 0,001), Sparse Categorical Crossentropy, lotes de 32, hasta 30 épocas con detención temprana y semilla 42.

### Dataset

`data/solicitudes.csv`, en UTF-8, con las columnas `texto`, `categoria`, `grupo` y `origen`. La meta es tener 800 solicitudes (200 por categoría) con expresiones venezolanas y errores ortográficos realistas. Se divide en 70% para entrenamiento, 15% para validación y 15% para pruebas, y las variantes de una misma solicitud siempre quedan en la misma partición. Los detalles están en [`data/dataset_info.md`](data/dataset_info.md).

### Metas de evaluación

| Métrica | Meta |
|---|---|
| Accuracy | 80% o más |
| F1 macro | 0,75 o más |

Las métricas se calculan sobre el conjunto de pruebas y se guardan en `artifacts/classifier/`, junto con la matriz de confusión.

### Interfaz

<p align="center">
  <img src="docs/interfaz-referencia.png" alt="Referencia de la interfaz" width="720">
</p>

<p align="center"><em>Referencia de diseño. La interfaz se construirá con Streamlit.</em></p>

## Estructura

```
app/                     Interfaz Streamlit
  main.py
  assets/                Logo y estilos
fixit/                   Paquete Python (backend)
  classifier/            Módulo 01
    config.py            Rutas, etiquetas e hiperparámetros
    data.py              Carga, limpieza y partición del dataset
    model.py             Arquitectura de la red
    train.py             Entrenamiento y exportación
    evaluate.py          Métricas y matriz de confusión
    predict.py           Carga del modelo, validación e inferencia
data/                    Dataset y su documentación
artifacts/classifier/    Modelo, etiquetas, métricas y gráficos generados
tests/                   Pruebas
docs/                    Especificación, logo y referencia de interfaz
```

Cada módulo nuevo se agrega como un subpaquete de `fixit/` y tiene su propia carpeta en `artifacts/`.

## Instalación

Requiere Python 3.13. No hace falta GPU.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Uso

```powershell
# Entrenar el modelo
.\.venv\Scripts\python.exe -m fixit.classifier.train

# Evaluar sobre el conjunto de pruebas
.\.venv\Scripts\python.exe -m fixit.classifier.evaluate

# Abrir la interfaz
.\.venv\Scripts\python.exe -m streamlit run app/main.py

# Ejecutar las pruebas
.\.venv\Scripts\python.exe -m pytest
```

La interfaz carga el modelo ya entrenado y no lo vuelve a entrenar en cada consulta.

## Alcance

Este repositorio no incluye cuentas de usuario, contratación de técnicos, pagos, geolocalización ni una aplicación móvil nativa. Las clasificaciones son orientativas y no un diagnóstico definitivo.
