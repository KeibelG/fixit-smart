import gc
import random

import components as ui
import streamlit as st

from fixit.classifier.predict import Classifier, Prediction, validate_input

TEXT_KEY = "request_text"
RESULT_KEY = "prediction"
ERROR_KEY = "input_error"
RUN_KEY = "analysis_count"
EXAMPLE_KEY = "example_request"


@st.cache_resource(show_spinner="Cargando el modelo...")
def load_classifier() -> Classifier:
    classifier = Classifier.load()
    # TensorFlow leaves ~400k long-lived objects; freezing them keeps every
    # automatic garbage collection from rescanning them on each request.
    gc.collect()
    gc.freeze()
    return classifier


@st.cache_data(show_spinner=False)
def example_prediction(text: str) -> Prediction:
    return load_classifier().predict(text)


def pick_example() -> None:
    current = st.session_state.get(EXAMPLE_KEY)
    options = [example for example in ui.EXAMPLE_REQUESTS if example != current]
    st.session_state[EXAMPLE_KEY] = random.choice(options)


def next_run() -> None:
    st.session_state[RUN_KEY] = st.session_state.get(RUN_KEY, 0) + 1


def analyze() -> None:
    next_run()
    text = st.session_state.get(TEXT_KEY, "")
    error = validate_input(text)
    st.session_state[RESULT_KEY] = None
    st.session_state[ERROR_KEY] = error
    if error:
        return
    try:
        st.session_state[RESULT_KEY] = load_classifier().predict(text)
    except FileNotFoundError:
        st.session_state[ERROR_KEY] = "El modelo no está disponible. Entrénalo antes de analizar solicitudes."


def reset() -> None:
    next_run()
    pick_example()
    st.session_state[TEXT_KEY] = ""
    st.session_state[RESULT_KEY] = None
    st.session_state[ERROR_KEY] = None


if EXAMPLE_KEY not in st.session_state:
    pick_example()
example = st.session_state[EXAMPLE_KEY]
run = st.session_state.get(RUN_KEY, 0)
form_column, result_column = st.columns([850, 660], gap="large")

with form_column:
    st.markdown(
        ui.intro(
            "Clasificador de solicitudes",
            "Analiza la descripción de una avería y sugiere la especialidad correspondiente.",
        ),
        unsafe_allow_html=True,
    )
    st.text_area(
        "Describe la avería",
        key=TEXT_KEY,
        height=205,
        placeholder=example,
        max_chars=500,
    )
    if st.session_state.get(ERROR_KEY):
        st.markdown(ui.error_message(st.session_state[ERROR_KEY], run), unsafe_allow_html=True)

    with st.container(horizontal=True, gap="small"):
        st.button("Analizar solicitud", type="primary", on_click=analyze)
        if st.session_state.get(TEXT_KEY) or st.session_state.get(RESULT_KEY):
            st.button("Nueva consulta", on_click=reset)

with result_column:
    try:
        prediction: Prediction | None = st.session_state.get(RESULT_KEY)
        if prediction is None:
            card = ui.result_card(example_prediction(example), example, run)
        else:
            card = ui.result_card(prediction, variant=run)
        st.markdown(card, unsafe_allow_html=True)
    except FileNotFoundError:
        st.markdown(
            ui.unavailable_card("El modelo todavía no está entrenado. Ejecuta: python -m fixit.classifier.train"),
            unsafe_allow_html=True,
        )
    else:
        if prediction is not None and prediction.is_conclusive:
            with st.container(key="fx_handoff"):
                if st.button("Estimar el precio de este servicio", key="fx_to_estimator"):
                    st.session_state[ui.SUGGESTED_CATEGORY_KEY] = prediction.category
                    st.switch_page("views/estimator.py")
