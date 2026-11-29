"""Build data/precios.csv: simulated labor prices for home repair services.

The pricing assumptions below exist only to generate training data. The app
never reads them; at runtime every price comes from the trained model.

price = (visit_fee + hourly_rate * hours ** 0.65 * complexity) * urgency * noise

Labor is charged per job more than per hour, so price grows sublinearly with
duration: a four-hour job does not cost four times a one-hour job. Calibrated
so the illustrative rows of the specification (section 9) come out close to
their listed amounts, with typical jobs between $15 and $70.
"""

import math
import random
from pathlib import Path

import pandas as pd

from fixit.categories import CATEGORIES
from fixit.estimator.catalog import (
    COMPLEXITY_LEVELS,
    DURATION_STEP_MINUTES,
    URGENCY_LEVELS,
    RepairType,
    repair_types_for,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT_DIR / "data" / "precios.csv"
SEED = 42
SCENARIOS_PER_CATEGORY = 150
VARIANTS_PER_SCENARIO = 2

HOURLY_RATE_USD: dict[str, float] = {
    "plomeria": 24.0,
    "electricidad": 24.0,
    "electrodomesticos": 26.0,
    "reparaciones_menores": 18.0,
}

VISIT_FEE_USD: dict[str, float] = {
    "fuga": 8.0, "destape": 9.0, "grifo": 7.0, "poceta": 8.0, "calentador": 12.0, "tuberia": 10.0,
    "tomacorriente": 7.0, "interruptor": 6.0, "luminaria": 8.0, "breaker": 10.0, "cortocircuito": 12.0,
    "cableado": 12.0,
    "lavadora": 14.0, "nevera": 16.0, "secadora": 14.0, "cocina": 14.0, "microondas": 10.0,
    "aire_acondicionado": 16.0,
    "cerradura": 7.0, "puerta": 6.0, "pintura": 10.0, "carpinteria": 8.0, "instalacion": 5.0, "vidrio": 10.0,
}

TYPICAL_MINUTES: dict[str, int] = {
    "fuga": 45, "destape": 60, "grifo": 40, "poceta": 50, "calentador": 90, "tuberia": 120,
    "tomacorriente": 40, "interruptor": 25, "luminaria": 45, "breaker": 75, "cortocircuito": 90, "cableado": 150,
    "lavadora": 90, "nevera": 100, "secadora": 75, "cocina": 70, "microondas": 45, "aire_acondicionado": 120,
    "cerradura": 40, "puerta": 50, "pintura": 180, "carpinteria": 80, "instalacion": 45, "vidrio": 60,
}

COMPLEXITY_MULTIPLIER = {"baja": 0.85, "media": 1.0, "alta": 1.25}
COMPLEXITY_DURATION_FACTOR = {"baja": 0.7, "media": 1.0, "alta": 1.5}
COMPLEXITY_WEIGHTS = (0.35, 0.40, 0.25)
URGENCY_MULTIPLIER = {"normal": 1.0, "urgente": 1.25}
DURATION_EXPONENT = 0.65
URGENCY_WEIGHTS = (0.7, 0.3)
NOISE_SD = 0.05
UNIFORM_DURATION_SHARE = 0.4
MIN_PRICE_USD = 10.0


def snap_minutes(minutes: float, repair: RepairType) -> int:
    snapped = int(round(minutes / DURATION_STEP_MINUTES) * DURATION_STEP_MINUTES)
    return max(repair.min_minutes, min(repair.max_minutes, snapped))


def sample_minutes(repair: RepairType, complexity: str, rng: random.Random) -> int:
    """Mostly realistic durations for the complexity, plus a uniform share so every admitted value is covered."""
    if rng.random() < UNIFORM_DURATION_SHARE:
        return snap_minutes(rng.uniform(repair.min_minutes, repair.max_minutes), repair)
    center = TYPICAL_MINUTES[repair.id] * COMPLEXITY_DURATION_FACTOR[complexity]
    return snap_minutes(center * math.exp(rng.gauss(0, 0.25)), repair)


def labor_price(repair: RepairType, complexity: str, urgency: str, minutes: int, rng: random.Random) -> float:
    hours = (minutes / 60) ** DURATION_EXPONENT
    base = VISIT_FEE_USD[repair.id] + HOURLY_RATE_USD[repair.category] * hours * COMPLEXITY_MULTIPLIER[complexity]
    noise = min(1.1, max(0.9, rng.gauss(1.0, NOISE_SD)))
    price = base * URGENCY_MULTIPLIER[urgency] * noise
    return max(MIN_PRICE_USD, round(price * 2) / 2)


def build_dataset() -> pd.DataFrame:
    rng = random.Random(SEED)
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str, str, int]] = set()
    group_number = 0

    for category in CATEGORIES:
        repairs = repair_types_for(category)
        built = 0
        while built < SCENARIOS_PER_CATEGORY:
            repair = repairs[built % len(repairs)]
            complexity = rng.choices(COMPLEXITY_LEVELS, weights=COMPLEXITY_WEIGHTS)[0]
            urgency = rng.choices(URGENCY_LEVELS, weights=URGENCY_WEIGHTS)[0]
            first = sample_minutes(repair, complexity, rng)
            shift = rng.choice((-15, -10, -5, 5, 10, 15))
            second = snap_minutes(first + shift, repair)
            keys = {(repair.id, complexity, urgency, first), (repair.id, complexity, urgency, second)}
            if first == second or keys & seen:
                continue
            seen |= keys
            group_number += 1
            for minutes in (first, second):
                rows.append({
                    "categoria": category,
                    "tipo_reparacion": repair.id,
                    "complejidad": complexity,
                    "urgencia": urgency,
                    "duracion_min": minutes,
                    "precio_usd": labor_price(repair, complexity, urgency, minutes, rng),
                    "origen": "simulado",
                    "grupo_id": f"PRE-{group_number:04d}",
                })
            built += 1

    return pd.DataFrame(rows)


def main() -> None:
    dataset = build_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"{len(dataset)} rows written to {OUTPUT_PATH.relative_to(ROOT_DIR)}")
    print(dataset.groupby("categoria")["precio_usd"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
