"""Services the estimator knows about and the input domain it was trained on.

This module holds names and admitted ranges only. Prices are never looked up
here: they always come from the trained model.
"""

from dataclasses import dataclass

from fixit.categories import CATEGORIES


@dataclass(frozen=True)
class RepairType:
    id: str
    name: str
    category: str
    min_minutes: int
    max_minutes: int


REPAIR_TYPES: tuple[RepairType, ...] = (
    RepairType("fuga", "Reparación de fuga", "plomeria", 15, 150),
    RepairType("destape", "Destape de tubería o desagüe", "plomeria", 20, 150),
    RepairType("grifo", "Cambio o reparación de grifo", "plomeria", 15, 90),
    RepairType("poceta", "Reparación de poceta", "plomeria", 20, 150),
    RepairType("calentador", "Instalación o reparación de calentador", "plomeria", 30, 180),
    RepairType("tuberia", "Cambio de tubería", "plomeria", 45, 240),
    RepairType("tomacorriente", "Reparación de tomacorriente", "electricidad", 15, 90),
    RepairType("interruptor", "Cambio de interruptor", "electricidad", 15, 60),
    RepairType("luminaria", "Instalación de lámpara o luminaria", "electricidad", 20, 120),
    RepairType("breaker", "Revisión de breaker o tablero", "electricidad", 30, 180),
    RepairType("cortocircuito", "Diagnóstico de cortocircuito", "electricidad", 30, 180),
    RepairType("cableado", "Cableado nuevo", "electricidad", 60, 240),
    RepairType("lavadora", "Reparación de lavadora", "electrodomesticos", 30, 180),
    RepairType("nevera", "Reparación de nevera", "electrodomesticos", 45, 180),
    RepairType("secadora", "Reparación de secadora", "electrodomesticos", 30, 150),
    RepairType("cocina", "Reparación de cocina u horno", "electrodomesticos", 30, 150),
    RepairType("microondas", "Reparación de microondas", "electrodomesticos", 20, 90),
    RepairType("aire_acondicionado", "Mantenimiento de aire acondicionado", "electrodomesticos", 45, 240),
    RepairType("cerradura", "Cambio o reparación de cerradura", "reparaciones_menores", 15, 90),
    RepairType("puerta", "Ajuste de puerta", "reparaciones_menores", 20, 120),
    RepairType("pintura", "Pintura de pared o habitación", "reparaciones_menores", 60, 240),
    RepairType("carpinteria", "Reparación de mueble o carpintería", "reparaciones_menores", 30, 180),
    RepairType("instalacion", "Instalación de repisas, cortinas o cuadros", "reparaciones_menores", 15, 120),
    RepairType("vidrio", "Cambio de vidrio de ventana", "reparaciones_menores", 30, 120),
)

REPAIR_TYPES_BY_ID: dict[str, RepairType] = {repair.id: repair for repair in REPAIR_TYPES}

COMPLEXITY_LEVELS: tuple[str, ...] = ("baja", "media", "alta")
URGENCY_LEVELS: tuple[str, ...] = ("normal", "urgente")

COMPLEXITY_NAMES: dict[str, str] = {"baja": "Baja", "media": "Media", "alta": "Alta"}
URGENCY_NAMES: dict[str, str] = {"normal": "Normal", "urgente": "Urgente"}

DURATION_STEP_MINUTES = 5


def format_duration(minutes: int) -> str:
    """Show a duration the way people say it: "45 min", "2 h", "1 h 30 min"."""
    hours, rest = divmod(int(minutes), 60)
    if hours and rest:
        return f"{hours} h {rest} min"
    if hours:
        return f"{hours} h"
    return f"{rest} min"


DURATION_CHOICE_STEP_MINUTES = 15


def duration_choices(repair: RepairType) -> tuple[int, ...]:
    """Durations offered in the form: the admitted range in quarter hours, always including both limits."""
    first_quarter = -(-repair.min_minutes // DURATION_CHOICE_STEP_MINUTES) * DURATION_CHOICE_STEP_MINUTES
    inner = range(first_quarter, repair.max_minutes + 1, DURATION_CHOICE_STEP_MINUTES)
    return tuple(sorted({repair.min_minutes, *inner, repair.max_minutes}))


def repair_types_for(category: str) -> tuple[RepairType, ...]:
    return tuple(repair for repair in REPAIR_TYPES if repair.category == category)


def _check_catalog() -> None:
    if len(REPAIR_TYPES_BY_ID) != len(REPAIR_TYPES):
        raise ValueError("Repair type ids must be unique")
    for repair in REPAIR_TYPES:
        if repair.category not in CATEGORIES:
            raise ValueError(f"Unknown category in {repair}")
        if not 0 < repair.min_minutes < repair.max_minutes:
            raise ValueError(f"Invalid duration range in {repair}")
        if repair.min_minutes % DURATION_STEP_MINUTES or repair.max_minutes % DURATION_STEP_MINUTES:
            raise ValueError(f"Duration range not aligned to {DURATION_STEP_MINUTES} minutes in {repair}")
    for category in CATEGORIES:
        if not repair_types_for(category):
            raise ValueError(f"No repair types for {category}")


_check_catalog()
