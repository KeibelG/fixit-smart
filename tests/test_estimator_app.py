from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fixit.classifier.config import MODEL_PATH as CLASSIFIER_MODEL_PATH
from fixit.estimator.config import MODEL_PATH as ESTIMATOR_MODEL_PATH

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "main.py"
ESTIMATOR_PAGE = "views/estimator.py"

pytestmark = pytest.mark.skipif(
    not (CLASSIFIER_MODEL_PATH.exists() and ESTIMATOR_MODEL_PATH.exists()),
    reason="Models not trained yet",
)


def rendered_html(app: AppTest) -> str:
    return "".join(block.value for block in app.markdown)


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


def open_estimator() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.switch_page(ESTIMATOR_PAGE).run()
    assert not app.exception
    return app


def fill(app: AppTest, category: str | None, repair: str | None, duration: int | None) -> AppTest:
    if category is not None:
        app.selectbox(key="est_category").set_value(category).run()
    if repair is not None:
        app.selectbox(key="est_repair").set_value(repair).run()
    if duration is not None:
        app.selectbox(key="est_duration").set_value(duration).run()
    return app


def calculate(app: AppTest) -> AppTest:
    button(app, "Calcular estimación").click().run()
    assert not app.exception
    return app


def test_initial_view_shows_example_estimate() -> None:
    html = rendered_html(open_estimator())
    assert '<h1 class="fx-title">Estimador de precios</h1>' in html
    assert "Resultado de ejemplo" in html
    assert 'class="fx-price"' in html
    assert "Estimación orientativa" not in html
    assert "Mano de obra o visita técnica" in html


def test_repair_types_follow_the_category() -> None:
    app = fill(open_estimator(), "electricidad", None, None)
    options = app.selectbox(key="est_repair").options
    assert "Reparación de tomacorriente" in options
    assert "Reparación de fuga" not in options


def test_valid_request_shows_a_price_with_two_decimals() -> None:
    app = calculate(fill(open_estimator(), "plomeria", "fuga", 60))
    html = rendered_html(app)
    assert '<h2 class="fx-card__title">Resultado</h2>' in html
    amount = app.session_state["est_result"].amount_usd
    assert amount > 0
    assert f'data-amount="{amount:.2f}"' in html
    shown = html.split('class="fx-price__amount"', 1)[1].split(">", 1)[1].split("<", 1)[0]
    assert shown.startswith("$") and len(shown.split(",")[1]) == 2
    assert "Duración aproximada" in html and "1 h" in html
    assert "·" not in html


@pytest.mark.parametrize(
    ("category", "repair", "duration", "expected"),
    [
        (None, None, None, "Selecciona la categoría del servicio."),
        ("plomeria", None, None, "Selecciona el tipo de reparación."),
        ("plomeria", "fuga", None, "Indica la duración aproximada del trabajo."),
    ],
)
def test_incomplete_or_out_of_domain_request_shows_error(
    category: str | None, repair: str | None, duration: int | None, expected: str
) -> None:
    app = calculate(fill(open_estimator(), category, repair, duration))
    html = rendered_html(app)
    assert expected in html
    assert app.session_state["est_result"] is None


def test_changing_category_clears_the_repair_type() -> None:
    app = fill(open_estimator(), "plomeria", "fuga", None)
    app.selectbox(key="est_category").set_value("electricidad").run()
    assert app.session_state["est_repair"] is None


def test_new_estimate_resets_the_form() -> None:
    app = calculate(fill(open_estimator(), "plomeria", "fuga", 60))
    button(app, "Nueva consulta").click().run()
    assert app.session_state["est_category"] is None
    assert app.session_state["est_repair"] is None
    assert app.session_state["est_duration"] is None
    assert app.session_state["est_result"] is None
    assert "Resultado de ejemplo" in rendered_html(app)


def test_classifier_category_is_prefilled_in_the_estimator() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.text_area(key="request_text").set_value("La nevera dejó de enfriar desde ayer.")
    button(app, "Analizar solicitud").click().run()
    button(app, "Estimar el precio de este servicio").click().run()
    assert not app.exception
    assert app.session_state["est_category"] == "electrodomesticos"
    assert app.session_state["est_example"].category == "electrodomesticos"
    assert app.selectbox(key="est_category").label == "Categoría (sugerida)"


def test_duration_options_follow_the_repair_type() -> None:
    app = fill(open_estimator(), "electricidad", "interruptor", None)
    assert app.selectbox(key="est_duration").options == ["15 min", "30 min", "45 min", "1 h"]


def test_duration_is_shown_in_hours_and_minutes() -> None:
    app = calculate(fill(open_estimator(), "plomeria", "tuberia", 135))
    assert app.session_state["est_result"].request.duration_min == 135
    assert "2 h 15 min" in rendered_html(app)


def test_duration_outside_the_new_range_is_cleared() -> None:
    app = fill(open_estimator(), "electricidad", "cableado", 240)
    app.selectbox(key="est_repair").set_value("interruptor").run()
    assert app.session_state["est_duration"] is None


def test_duration_inside_the_new_range_is_kept() -> None:
    app = fill(open_estimator(), "plomeria", "fuga", 60)
    app.selectbox(key="est_repair").set_value("tuberia").run()
    assert app.session_state["est_duration"] == 60


def test_fields_unlock_after_choosing_a_category() -> None:
    app = open_estimator()
    for key in ("est_repair", "est_complexity", "est_urgency", "est_duration"):
        assert app.selectbox(key=key).disabled, key
    app.selectbox(key="est_category").set_value("plomeria").run()
    for key in ("est_repair", "est_complexity", "est_urgency"):
        assert not app.selectbox(key=key).disabled, key
    assert app.selectbox(key="est_duration").disabled
