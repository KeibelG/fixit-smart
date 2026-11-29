# Dataset: solicitudes.csv

Solicitudes de servicios técnicos del hogar escritas en español, cada una etiquetada con su especialidad. Todo el contenido es simulado y no contiene información personal real.

## Resumen

| Categoría | Etiqueta | Prefijo de grupo | Registros |
|---|---|---|---|
| Plomería | `plomeria` | `plo` | 200 |
| Electricidad | `electricidad` | `ele` | 208 |
| Electrodomésticos | `electrodomesticos` | `edo` | 250 |
| Reparaciones menores | `reparaciones_menores` | `rep` | 200 |
| **Total** | | | **858** |

Codificación UTF-8, separador coma.

## Columnas

| Columna | Descripción |
|---|---|
| `texto` | Descripción de la avería. |
| `categoria` | Etiqueta de la especialidad. |
| `grupo` | Identificador de la solicitud base, por ejemplo `plo-001`. La solicitud y su variante comparten grupo. |
| `origen` | `simulado` para la solicitud escrita a mano, `simulado_variante` para la generada a partir de ella. |

## Procedencia

1. **Solicitudes base** (`data/raw/solicitudes_base.csv`): 429 solicitudes escritas a mano con vocabulario venezolano (poceta, tobo, lavaplatos por fregadero, breaker, bombillo, sócate, friso, corneta, botar agua, se bota la luz). Empezaron siendo 100 por categoría; luego se ampliaron como se explica en "Ampliación por aparatos".
2. **Variantes** (`scripts/build_dataset.py`): cada solicitud base genera una variante que imita la escritura informal de un usuario real. Se combinan al azar entre 2 y 4 transformaciones:
   - minúsculas, sin tildes o sin el punto final;
   - saludos o cierres (`buenas, ...`, `... porfa`, `... urgente`);
   - abreviaturas (`q`, `xq`, `pa`, `ta`, `tb`);
   - errores ortográficos comunes (`ai`, `ase`, `yave`, `votando`, `nebera`, `serradura`);
   - sin comas.

La generación usa la semilla 42, así que el resultado siempre es el mismo. Para regenerar el dataset:

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py
```

## Ampliación por aparatos

La primera versión solo tenía electrodomésticos grandes (nevera, lavadora, cocina, aire acondicionado). Una prueba con "El televisor no enciende y se queda en negro" salió como electricidad: "televisor" no aparecía nunca y "tele" solo aparecía en filas de electricidad ("el enchufe donde conecto la tele"). Para corregirlo se agregaron, sin quitar ninguna fila original:

- 25 solicitudes de electrodomésticos con aparatos que faltaban: televisor, equipo de sonido, cafetera, plancha, aspiradora, freidora de aire, tostadora, horno eléctrico, ventilador de pie, batidora, licuadora, termo eléctrico, olla arrocera, máquina de coser, dispensador de agua y pantallas que se quedan en negro.
- 4 solicitudes de contraste en electricidad, donde se nombra un aparato pero la falla es de la instalación ("cuando conecto el televisor se bota el breaker").

La frase original del televisor no se agregó al entrenamiento: se usa como prueba de regresión. Antes de elegir esta opción se comparó con otra que sustituía filas para mantener 200 por categoría, entrenando cada una con 9 combinaciones de semillas. Sumar filas dio mejores resultados en las pruebas y en el conjunto independiente, y la clasificación de aparatos pasó del 50% al 100% de aciertos en los 9 entrenamientos.

## Partición

Las dos filas de un mismo `grupo` son casi idénticas, así que la partición 70/15/15 debe hacerse **por grupo** y estratificada por categoría. Si no, el conjunto de pruebas tendría copias casi exactas de filas de entrenamiento y las métricas saldrían infladas.

## Conjunto independiente

`solicitudes_independientes.csv` tiene 68 solicitudes (17 por categoría) con solo las columnas `texto` y `categoria`. Se escribieron aparte, con otra redacción y sin variantes generadas, y no se usan ni para entrenar ni para ajustar el modelo. Solo sirven para comprobar cómo se desempeña con solicitudes que nunca vio (sección 10 de la especificación).

## Reglas de calidad aplicadas

- [x] Todos los datos marcados como simulados en `origen`.
- [x] Etiquetas revisadas a mano.
- [x] Sin duplicados (comparando en minúsculas).
- [x] Sin información personal real.
- [x] Se excluyeron las solicitudes ambiguas o que mezclan varias averías. Por ejemplo, el agua que bota el aire acondicionado se deja solo en electrodomésticos y las conexiones de agua del calentador, solo en plomería.
