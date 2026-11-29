# Dataset: solicitudes.csv

Codificación UTF-8. Meta: 800 registros, 200 por categoría.

## Columnas

| Columna | Descripción |
|---|---|
| `texto` | Descripción de la avería en español. |
| `categoria` | `plomeria`, `electricidad`, `electrodomesticos` o `reparaciones_menores`. |
| `grupo` | Identificador compartido por variantes casi idénticas de una misma solicitud. Todas las filas de un grupo van a la misma partición. |
| `origen` | Procedencia del registro (por ejemplo, `simulado`). |

## Procedencia

Pendiente de documentar.

## Reglas de calidad

- Identificar los datos simulados.
- Verificar etiquetas.
- Eliminar duplicados.
- Excluir información personal real.
- Revisar solicitudes ambiguas o que mezclen varias averías.
