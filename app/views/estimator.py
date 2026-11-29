import gc
import random

import components as ui
import streamlit as st

from fixit.categories import CATEGORIES, CATEGORY_NAMES
from fixit.estimator.catalog import (
    COMPLEXITY_LEVELS,
    COMPLEXITY_NAMES,
    REPAIR_TYPES_BY_ID,
    URGENCY_LEVELS,
    URGENCY_NAMES,
    duration_choices,
    format_duration,
    repair_types_for,
)
from fixit.estimator.predict import (
    InvalidPredictionError,
    PriceEstimate,
    PriceEstimator,
    ServiceRequest,
    validate_request,
)

CATEGORY_KEY = "est_category"
REPAIR_KEY = "est_repair"
COMPLEXITY_KEY = "est_complexity"
URGENCY_KEY = "est_urgency"
DURATION_KEY = "est_duration"
RESULT_KEY = "est_result"
ERROR_KEY = "est_error"
RUN_KEY = "est_run"
EXAMPLE_KEY = "est_example"
PREFILLED_KEY = "est_prefilled_category"

DEFAULT_COMPLEXITY = "media"
DEFAULT_URGENCY = "normal"
MODEL_UNAVAILABLE = "El modelo de precios no está disponible, así que no se puede calcular una estimación."
INVALID_PREDICTION = (
    "El modelo no generó un precio válido para estos datos, así que no se muestra ninguna estimación. "
    "Revisa los valores e inténtalo de nuevo."
)


@st.cache_resource(show_spinner="Cargando el modelo de precios...")
def load_estimator() -> PriceEstimator:
    estimator = PriceEstimator.load()
    gc.collect()
    gc.freeze()
    return estimator


@st.cache_data(show_spinner=False)
def example_estimate(category: str, repair_type: str, complexity: str, urgency: str, duration: int) -> PriceEstimate:
    return load_estimator().estimate(ServiceRequest(category, repair_type, complexity, urgency, duration))


def pick_example(category: str | None = None) -> None:
    current = st.session_state.get(EXAMPLE_KEY)
    options = [example for example in ui.EXAMPLE_SERVICES if example != current]
    same_category = [example for example in options if example.category == category]
    st.session_state[EXAMPLE_KEY] = random.choice(same_category or options)


def next_run() -> None:
    st.session_state[RUN_KEY] = st.session_state.get(RUN_KEY, 0) + 1


def current_request() -> ServiceRequest:
    return ServiceRequest(
        category=st.session_state.get(CATEGORY_KEY),
        repair_type=st.session_state.get(REPAIR_KEY),
        complexity=st.session_state.get(COMPLEXITY_KEY),
        urgency=st.session_state.get(URGENCY_KEY),
        duration_min=st.session_state.get(DURATION_KEY),
    )


def on_category_change() -> None:
    st.session_state[REPAIR_KEY] = None
    st.session_state[DURATION_KEY] = None


def on_repair_change() -> None:
    repair = REPAIR_TYPES_BY_ID.get(st.session_state.get(REPAIR_KEY))
    if repair is None or st.session_state.get(DURATION_KEY) not in duration_choices(repair):
        st.session_state[DURATION_KEY] = None


def estimate() -> None:
    next_run()
    request = current_request()
    st.session_state[RESULT_KEY] = None
    st.session_state[ERROR_KEY] = validate_request(request)
    if st.session_state[ERROR_KEY]:
        return
    try:
        st.session_state[RESULT_KEY] = load_estimator().estimate(request)
    except FileNotFoundError:
        st.session_state[ERROR_KEY] = MODEL_UNAVAILABLE
    except InvalidPredictionError:
        st.session_state[ERROR_KEY] = INVALID_PREDICTION


def reset() -> None:
    next_run()
    pick_example()
    st.session_state[CATEGORY_KEY] = None
    st.session_state[REPAIR_KEY] = None
    st.session_state[COMPLEXITY_KEY] = DEFAULT_COMPLEXITY
    st.session_state[URGENCY_KEY] = DEFAULT_URGENCY
    st.session_state[DURATION_KEY] = None
    st.session_state[RESULT_KEY] = None
    st.session_state[ERROR_KEY] = None
    st.session_state[PREFILLED_KEY] = None


suggested = st.session_state.pop(ui.SUGGESTED_CATEGORY_KEY, None)
if suggested in CATEGORIES:
    st.session_state[CATEGORY_KEY] = suggested
    st.session_state[REPAIR_KEY] = None
    st.session_state[DURATION_KEY] = None
    st.session_state[RESULT_KEY] = None
    st.session_state[ERROR_KEY] = None
    st.session_state[PREFILLED_KEY] = suggested
    pick_example(suggested)

for key, default in (
    (CATEGORY_KEY, None),
    (REPAIR_KEY, None),
    (COMPLEXITY_KEY, DEFAULT_COMPLEXITY),
    (URGENCY_KEY, DEFAULT_URGENCY),
    (DURATION_KEY, None),
):
    st.session_state.setdefault(key, default)
if EXAMPLE_KEY not in st.session_state:
    pick_example()
run = st.session_state.get(RUN_KEY, 0)
form_column, result_column = st.columns([850, 660], gap="large")

with form_column:
    st.markdown(
        ui.intro("Estimador de precios", "Obtén una estimación del costo del servicio técnico."),
        unsafe_allow_html=True,
    )
    with st.container(key="fx_estimator_form"):
        prefilled = st.session_state.get(CATEGORY_KEY) is not None and (
            st.session_state.get(CATEGORY_KEY) == st.session_state.get(PREFILLED_KEY)
        )
        category_column, repair_column = st.columns(2, gap="medium")
        with category_column:
            category = st.selectbox(
                "Categoría (sugerida)" if prefilled else "Categoría",
                options=CATEGORIES,
                format_func=CATEGORY_NAMES.get,
                placeholder="Selecciona una categoría",
                key=CATEGORY_KEY,
                on_change=on_category_change,
                filter_mode=None,
                help="Precargada con la especialidad que sugirió el clasificador." if prefilled else None,
            )
        with repair_column:
            repair_type = st.selectbox(
                "Tipo de reparación",
                options=[repair.id for repair in repair_types_for(category)] if category else [],
                format_func=lambda repair_id: REPAIR_TYPES_BY_ID[repair_id].name,
                placeholder="Selecciona el trabajo" if category else "Primero elige una categoría",
                key=REPAIR_KEY,
                on_change=on_repair_change,
                disabled=not category,
                filter_mode=None,
            )

        complexity_column, urgency_column = st.columns(2, gap="medium")
        with complexity_column:
            st.selectbox(
                "Complejidad",
                options=COMPLEXITY_LEVELS,
                format_func=COMPLEXITY_NAMES.get,
                key=COMPLEXITY_KEY,
                disabled=not category,
                filter_mode=None,
            )
        with urgency_column:
            st.selectbox(
                "Urgencia",
                options=URGENCY_LEVELS,
                format_func=URGENCY_NAMES.get,
                key=URGENCY_KEY,
                disabled=not category,
                filter_mode=None,
            )

        repair = REPAIR_TYPES_BY_ID.get(repair_type) if repair_type else None
        st.selectbox(
            "Duración aproximada",
            options=duration_choices(repair) if repair else [],
            format_func=format_duration,
            placeholder="Selecciona la duración" if repair else "Primero elige el tipo de reparación",
            key=DURATION_KEY,
            disabled=repair is None,
            filter_mode=None,
        )

    if st.session_state.get(ERROR_KEY):
        st.markdown(ui.error_message(st.session_state[ERROR_KEY], run), unsafe_allow_html=True)

    with st.container(horizontal=True, gap="small"):
        st.button("Calcular estimación", type="primary", on_click=estimate)
        st.button("Nueva consulta", on_click=reset)

with result_column:
    result: PriceEstimate | None = st.session_state.get(RESULT_KEY)
    try:
        if result is None:
            example = st.session_state[EXAMPLE_KEY]
            card = ui.price_card(
                example_estimate(
                    example.category,
                    example.repair_type,
                    example.complexity,
                    example.urgency,
                    int(example.duration_min),
                ),
                is_example=True,
                variant=run,
            )
        else:
            card = ui.price_card(result, variant=run)
    except FileNotFoundError:
        card = ui.unavailable_card(
            "El modelo de precios todavía no está entrenado. Ejecuta: python -m fixit.estimator.train"
        )
    except InvalidPredictionError:
        card = ui.unavailable_card(INVALID_PREDICTION)
    st.markdown(card, unsafe_allow_html=True)
