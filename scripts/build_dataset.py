"""Build data/solicitudes.csv from the hand-written base requests.

Each base request gets one noisy variant (informal Venezuelan writing, typos,
missing accents). Both rows share the same `grupo` so they always land in the
same partition and the test split never sees a near-copy of a training row.
"""

import random
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT_DIR / "data" / "raw" / "solicitudes_base.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "solicitudes.csv"
SEED = 42

GROUP_PREFIXES: dict[str, str] = {
    "plomeria": "plo",
    "electricidad": "ele",
    "electrodomesticos": "edo",
    "reparaciones_menores": "rep",
}

GREETINGS = ("buenas, ", "hola, ", "buenas tardes, ", "epa, ", "disculpe, ", "buen dia, ")
CLOSINGS = (" porfa", " urgente", ", ayuda", ", necesito un tecnico", " q hago", ", gracias")

INFORMAL_WORDS: dict[str, str] = {
    "que": "q",
    "porque": "xq",
    "por favor": "porfa",
    "también": "tb",
    "para": "pa",
    "está": "ta",
    "nada": "na",
    "todo": "to",
}

TYPOS: dict[str, str] = {
    "hace": "ase",
    "hay": "ai",
    "ahora": "aora",
    "llave": "yave",
    "llaves": "yaves",
    "botando": "votando",
    "bota": "vota",
    "hacer": "aser",
    "cocina": "cosina",
    "nevera": "nebera",
    "lavadora": "labadora",
    "breaker": "breker",
    "huele": "uele",
    "hornillas": "ornillas",
    "horno": "orno",
    "cerradura": "serradura",
    "necesito": "nesesito",
    "pared": "pare",
    "tubería": "tuberia",
}


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(c for c in decomposed if unicodedata.category(c) != "Mn" or c == "̃")
    return unicodedata.normalize("NFC", kept)


def replace_words(text: str, mapping: dict[str, str], rng: random.Random, limit: int) -> str:
    candidates = [w for w in mapping if re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE)]
    for word in rng.sample(candidates, k=min(limit, len(candidates))):
        text = re.sub(rf"\b{re.escape(word)}\b", mapping[word], text, count=1, flags=re.IGNORECASE)
    return text


def lowercase(text: str, rng: random.Random) -> str:
    return text.lower()


def drop_accents(text: str, rng: random.Random) -> str:
    return strip_accents(text)


def drop_final_period(text: str, rng: random.Random) -> str:
    return text.rstrip(".")


def add_greeting(text: str, rng: random.Random) -> str:
    return rng.choice(GREETINGS) + text[0].lower() + text[1:]


def add_closing(text: str, rng: random.Random) -> str:
    return text.rstrip(".") + rng.choice(CLOSINGS)


def use_informal_words(text: str, rng: random.Random) -> str:
    return replace_words(text, INFORMAL_WORDS, rng, limit=2)


def add_typos(text: str, rng: random.Random) -> str:
    return replace_words(text, TYPOS, rng, limit=2)


def drop_commas(text: str, rng: random.Random) -> str:
    return text.replace(",", "")


TRANSFORMS: tuple[Callable[[str, random.Random], str], ...] = (
    lowercase,
    drop_accents,
    drop_final_period,
    add_greeting,
    add_closing,
    use_informal_words,
    add_typos,
    drop_commas,
)


def make_variant(text: str, rng: random.Random, seen: set[str]) -> str:
    for _ in range(50):
        variant = text
        for transform in rng.sample(TRANSFORMS, k=rng.randint(2, 4)):
            variant = transform(variant, rng)
        variant = re.sub(r"\s+", " ", variant).strip()
        if variant.lower() != text.lower() and variant.lower() not in seen:
            return variant
    raise ValueError(f"Could not build a distinct variant for: {text}")


def build_dataset() -> pd.DataFrame:
    base = pd.read_csv(BASE_PATH, encoding="utf-8")
    rng = random.Random(SEED)
    seen = set(base["texto"].str.lower())
    counters = dict.fromkeys(GROUP_PREFIXES, 0)
    rows: list[dict[str, str]] = []

    for text, category in base[["texto", "categoria"]].itertuples(index=False):
        counters[category] += 1
        group = f"{GROUP_PREFIXES[category]}-{counters[category]:03d}"
        variant = make_variant(text, rng, seen)
        seen.add(variant.lower())
        rows.append({"texto": text, "categoria": category, "grupo": group, "origen": "simulado"})
        rows.append({"texto": variant, "categoria": category, "grupo": group, "origen": "simulado_variante"})

    return pd.DataFrame(rows)


def main() -> None:
    dataset = build_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"{len(dataset)} rows written to {OUTPUT_PATH.relative_to(ROOT_DIR)}")
    print(dataset["categoria"].value_counts().to_string())


if __name__ == "__main__":
    main()
