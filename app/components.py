from html import escape
from pathlib import Path

import streamlit as st

from fixit.categories import CATEGORY_NAMES
from fixit.classifier.predict import Prediction
from fixit.estimator.catalog import REPAIR_TYPES_BY_ID, format_duration
from fixit.estimator.predict import PriceEstimate, ServiceRequest

APP_DIR = Path(__file__).resolve().parent
STYLESHEET_PATH = APP_DIR / "assets" / "styles.css"
RUNTIME_SCRIPT_PATH = APP_DIR / "assets" / "runtime.js"
LOGO_URL = "app/static/logo.png"
FAVICON_PATH = APP_DIR / "static" / "favicon.ico"

SUGGESTED_CATEGORY_KEY = "suggested_category"

EXAMPLE_REQUESTS: tuple[str, ...] = (
    "Mi lavadora enciende, pero no centrifuga.",
    "La nevera dejó de enfriar desde ayer.",
    "El microondas prende pero no calienta la comida.",
    "El grifo de la cocina gotea toda la noche.",
    "Hay una filtración de agua en la pared del baño.",
    "Se bota el breaker cada vez que prendo el aire acondicionado.",
    "El tomacorriente de la sala echa chispas al conectar algo.",
    "El bombillo del pasillo parpadea todo el tiempo.",
    "La cerradura de la puerta principal se trabó y no abre.",
    "La puerta del closet se salió del riel.",
    "Quiero pintar la sala porque la pintura está pelada.",
)

EXAMPLE_SERVICES: tuple[ServiceRequest, ...] = (
    ServiceRequest("plomeria", "fuga", "media", "normal", 60),
    ServiceRequest("electricidad", "tomacorriente", "media", "normal", 60),
    ServiceRequest("electrodomesticos", "lavadora", "alta", "urgente", 120),
    ServiceRequest("reparaciones_menores", "cerradura", "media", "normal", 45),
    ServiceRequest("electrodomesticos", "nevera", "media", "normal", 90),
    ServiceRequest("plomeria", "destape", "baja", "urgente", 45),
    ServiceRequest("electricidad", "breaker", "alta", "normal", 120),
    ServiceRequest("reparaciones_menores", "pintura", "media", "normal", 180),
)

MODULES: tuple[str, ...] = ("Clasificador", "Estimador", "Fotografías", "Satisfacción")


def render_header(current: str, pages: dict[str, st.Page]) -> None:
    """Logo plus module navigation. Available modules use st.page_link so switching keeps the session."""
    with st.container(key="fx_header", horizontal=True, vertical_alignment="center", gap=None):
        logo = f'<img class="fx-header__logo" src="{LOGO_URL}" alt="FixIt Smart" width="233" height="72">'
        st.html(logo, width="content")
        with st.container(key="fx_nav", horizontal=True, vertical_alignment="center", gap=None, width="content"):
            for name in MODULES:
                page = pages.get(name)
                if page is None:
                    soon = f'<span class="fx-nav__item fx-nav__item--soon" title="Próximamente">{name}</span>'
                    st.html(soon, width="content")
                elif name == current:
                    active = f'<span class="fx-nav__item fx-nav__item--active" aria-current="page">{name}</span>'
                    st.html(active, width="content")
                else:
                    st.page_link(page, label=name)
        st.html(f"<script>{RUNTIME_SCRIPT_PATH.read_text(encoding='utf-8')}</script>", unsafe_allow_javascript=True)


def intro(title: str, subtitle: str) -> str:
    return f'<h1 class="fx-title">{escape(title)}</h1><p class="fx-subtitle">{escape(subtitle)}</p>'


def error_message(message: str, variant: int = 0) -> str:
    return f'<div class="fx-error fx-v{variant % 2}" role="alert">{escape(message)}</div>'


def score_bars(prediction: Prediction) -> str:
    fill_class = "fx-scores__fill" if prediction.is_conclusive else "fx-scores__fill fx-scores__fill--muted"
    rows = []
    for label, score in sorted(prediction.scores.items(), key=lambda item: item[1], reverse=True):
        percent = round(score * 100)
        rows.append(
            '<div class="fx-scores__row">'
            f'<span class="fx-scores__name">{escape(CATEGORY_NAMES[label])}</span>'
            f'<div class="fx-scores__track" role="progressbar" aria-valuenow="{percent}" '
            f'aria-valuemin="0" aria-valuemax="100" aria-label="{escape(CATEGORY_NAMES[label])}">'
            f'<div class="{fill_class}" style="width:{percent}%"></div></div>'
            f'<span class="fx-scores__value">{percent}%</span>'
            "</div>"
        )
    return f'<div class="fx-scores">{"".join(rows)}</div>'


def suggestion(prediction: Prediction) -> str:
    if prediction.is_conclusive:
        return (
            '<p class="fx-card__label">Especialidad sugerida</p>'
            f'<span class="fx-badge">{escape(CATEGORY_NAMES[prediction.category])}</span>'
        )
    return (
        '<div class="fx-notice">'
        '<p class="fx-notice__title">Necesitamos más detalles</p>'
        '<p class="fx-notice__text">La descripción no basta para sugerir una especialidad con seguridad. '
        "Indica qué equipo o parte de la casa falla y qué está pasando.</p>"
        "</div>"
    )


def card_heading(example_text: str | None) -> str:
    if example_text:
        return (
            '<h2 class="fx-card__title">Resultado de ejemplo'
            f'<span class="fx-card__example">Para: «{escape(example_text)}»</span></h2>'
        )
    return '<h2 class="fx-card__title">Resultado</h2>'


def result_card(prediction: Prediction, example_text: str | None = None, variant: int = 0) -> str:
    return (
        f'<section class="fx-card fx-v{variant % 2}" aria-live="polite">'
        f"{card_heading(example_text)}"
        f'<div class="fx-card__section">{suggestion(prediction)}</div>'
        '<div class="fx-card__section">'
        '<p class="fx-card__label">Puntuaciones del modelo</p>'
        f"{score_bars(prediction)}"
        "</div>"
        "</section>"
    )


def format_usd(amount: float) -> str:
    """Venezuelan notation: thousands with dots, decimals with a comma."""
    whole, cents = f"{amount:,.2f}".split(".")
    return f"${whole.replace(',', '.')},{cents}"


def price_amount(amount: float, run: int) -> str:
    """Final price as text; the runtime script counts up to it when a new estimate appears."""
    return f'<span class="fx-price__amount" data-amount="{amount:.2f}" data-run="{run}">{format_usd(amount)}</span>'


def price_card(estimate: PriceEstimate, is_example: bool = False, variant: int = 0) -> str:
    request = estimate.request
    repair = REPAIR_TYPES_BY_ID[request.repair_type]
    title = "Resultado de ejemplo" if is_example else "Resultado"
    details = (
        ("Categoría", CATEGORY_NAMES[request.category]),
        ("Tipo de reparación", repair.name),
        ("Duración aproximada", format_duration(int(request.duration_min))),
    )
    rows = "".join(
        f'<div class="fx-summary__row"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
        for label, value in details
    )
    return (
        f'<section class="fx-card fx-v{variant % 2}" aria-live="polite">'
        f'<h2 class="fx-card__title">{title}</h2>'
        '<div class="fx-card__section">'
        '<p class="fx-card__label">Precio estimado</p>'
        f'<p class="fx-price">{price_amount(estimate.amount_usd, variant)}'
        '<span class="fx-price__currency">USD</span></p>'
        '<p class="fx-price__scope">Mano de obra o visita técnica</p>'
        "</div>"
        '<div class="fx-card__section">'
        '<p class="fx-card__label">Resumen del servicio</p>'
        f'<dl class="fx-summary">{rows}</dl>'
        "</div>"
        "</section>"
    )


def unavailable_card(message: str) -> str:
    return (
        '<section class="fx-card">'
        '<h2 class="fx-card__title">Resultado</h2>'
        f'<div class="fx-card__section"><p class="fx-placeholder">{escape(message)}</p></div>'
        "</section>"
    )
