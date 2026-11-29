# Dataset: precios.csv

Precios simulados de mano de obra o visita técnica para servicios del hogar, en dólares estadounidenses. Todos los registros son simulados (`origen = simulado`) y no representan tarifas reales ni cotizaciones.

## Resumen

| Categoría | Tipos de reparación | Registros | Precio mediano |
|---|---|---|---|
| Plomería | 6 | 300 | $39,50 |
| Electricidad | 6 | 300 | $39,50 |
| Electrodomésticos | 6 | 300 | $52,00 |
| Reparaciones menores | 6 | 300 | $30,00 |
| **Total** | **24** | **1.200** | **$39,50** |

Codificación UTF-8, separador coma. La especificación proponía 800 registros como meta orientativa; se usan 1.200 porque, con 800, el modelo se equivocaba más en las combinaciones poco frecuentes (ver "Cobertura").

## Columnas

| Columna | Tipo | Descripción |
|---|---|---|
| `categoria` | Texto | Una de las cuatro categorías. |
| `tipo_reparacion` | Texto | Trabajo dentro de la categoría. Los tipos y sus rangos de duración están en `fixit/estimator/catalog.py`. |
| `complejidad` | Texto | `baja`, `media` o `alta`. |
| `urgencia` | Texto | `normal` o `urgente`. |
| `duracion_min` | Entero | Duración del trabajo en minutos, en pasos de 5 y dentro del rango admitido del tipo. |
| `precio_usd` | Decimal | Precio objetivo de mano de obra o visita, redondeado a $0,50. |
| `origen` | Texto | `simulado`. |
| `grupo_id` | Texto | Escenario. Cada escenario tiene dos variantes con duraciones cercanas; ambas van siempre a la misma partición. |

## Supuestos de precios

El generador (`scripts/build_price_dataset.py`) calcula cada precio con esta regla y le suma un ruido de ±5%:

```
precio = (tarifa de visita + tarifa por hora × horas^0,65 × complejidad) × urgencia
```

| Supuesto | Valor |
|---|---|
| Tarifa por hora | Plomería $24, electricidad $24, electrodomésticos $26, reparaciones menores $18 |
| Tarifa de visita | De $5 (instalaciones sencillas) a $16 (nevera, aire acondicionado), según el tipo |
| Exponente de duración | 0,65: la mano de obra se cobra más por trabajo que por hora, así que 4 horas no cuestan 4 veces lo que cuesta 1 hora |
| Complejidad | Baja ×0,85, media ×1,00, alta ×1,25 |
| Urgencia | Normal ×1,00, urgente ×1,25 |
| Precio mínimo | $10 |

Con estos supuestos, los ejemplos ilustrativos de la especificación (sección 9) quedan así:

| Servicio | Especificación | Regla |
|---|---|---|
| Plomería, fuga, baja, normal, 30 min | $20,00 | $21,00 |
| Electricidad, tomacorriente, media, normal, 60 min | $35,00 | $31,00 |
| Electrodomésticos, lavadora, alta, urgente, 120 min | $85,00 | $81,25 |
| Plomería, fuga, media, urgente, 60 min | $50,00 | $40,00 |
| Reparaciones menores, cerradura, media, normal, 45 min | $30,00 | $21,93 |

La primera versión usaba una tarifa lineal por hora y recargos de ×1,30. Daba precios poco realistas en los trabajos largos (una pintura de 4 h, alta y urgente costaba $218), por lo que se recalibró a la regla actual. Con ella, una reparación menor típica (complejidad media, urgencia normal) cuesta entre $12 y $54.

## Cobertura

El 60% de las duraciones se toma alrededor de la duración típica de cada complejidad, y el 40% de forma uniforme en todo el rango admitido. Sin esa parte uniforme, combinaciones como "complejidad alta y muy corta" casi no aparecían, y el modelo tenía que extrapolar en ellas.

Para elegir el tamaño y la cobertura se comparó el modelo contra la regla, sin ruido, en las 3.750 combinaciones que permite el formulario:

| Datos | Error medio | p95 | Máximo | Combinaciones con más de 15% de error |
|---|---|---|---|---|
| 800 registros, 40% uniforme | $1,52 | $4,65 | $10,84 | 1,6% |
| 800 registros, 60% uniforme | $1,44 | $4,10 | $9,24 | 1,4% |
| **1.200 registros, 40% uniforme** | **$0,94** | **$2,81** | **$7,49** | **0,4%** |
| 1.200 registros, 60% uniforme | $1,05 | $3,21 | $8,71 | 0,7% |

## Partición y reglas de calidad

La partición es 70/15/15, estratificada por categoría y hecha por `grupo_id`, para que las dos variantes de un escenario nunca queden en particiones distintas. Los preprocesadores (StringLookup y Normalization) se ajustan solo con los datos de entrenamiento.

- [x] Sin duplicados (misma combinación de características).
- [x] Solo combinaciones válidas: cada tipo de reparación pertenece a su categoría.
- [x] Precios positivos y duraciones dentro del rango admitido de cada tipo.
- [x] Supuestos de generación documentados en este archivo.

Para regenerar el dataset:

```powershell
.\.venv\Scripts\python.exe scripts/build_price_dataset.py
```
