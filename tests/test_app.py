import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fixit.classifier.config import MODEL_PATH
from fixit.classifier.predict import Classifier

APP_DIR = Path(__file__).resolve().parents[1] / "app"
APP_PATH = APP_DIR / "main.py"
sys.path.insert(0, str(APP_DIR))

from components import EXAMPLE_REQUESTS  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model not trained yet")


def rendered_html(app: AppTest) -> str:
    return "".join(block.value for block in app.markdown)


def run_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    assert not app.exception
    return app


def analyze(app: AppTest, text: str) -> AppTest:
    app.text_area(key="request_text").set_value(text)
    app.button[0].click().run()
    assert not app.exception
    return app


def test_initial_view_shows_example_result() -> None:
    app = run_app()
    html = rendered_html(app)
    example = app.session_state["example_request"]
    assert example in EXAMPLE_REQUESTS
    assert '<h1 class="fx-title">Clasificador de solicitudes</h1>' in html
    assert "Resultado de ejemplo" in html
    assert f"Para: «{example}»" in html
    assert '<span class="fx-badge">' in html
    assert app.text_area(key="request_text").placeholder == example


@pytest.mark.parametrize("example", EXAMPLE_REQUESTS)
def test_every_example_is_conclusive(example: str) -> None:
    assert Classifier.load().predict(example).is_conclusive


def test_clear_request_shows_suggested_specialty() -> None:
    html = rendered_html(analyze(run_app(), "El grifo de la cocina gotea toda la noche."))
    assert '<h2 class="fx-card__title">Resultado</h2>' in html
    assert '<span class="fx-badge">Plomería</span>' in html
    assert html.count('class="fx-scores__row"') == 4


def test_vague_request_asks_for_more_details() -> None:
    html = rendered_html(analyze(run_app(), "hola buenas tardes necesito ayuda"))
    assert "Necesitamos más detalles" in html
    assert '<span class="fx-badge">' not in html
    assert "Especialidad sugerida" not in html


def test_short_request_shows_validation_error() -> None:
    html = rendered_html(analyze(run_app(), "grifo"))
    assert 'class="fx-error fx-v' in html
    assert "Resultado de ejemplo" in html


def test_new_query_clears_form_and_changes_example() -> None:
    app = analyze(run_app(), "La nevera no enfría nada desde ayer.")
    previous_example = app.session_state["example_request"]
    reset_button = next(button for button in app.button if button.label == "Nueva consulta")
    reset_button.click().run()
    assert app.text_area(key="request_text").value == ""
    assert "Resultado de ejemplo" in rendered_html(app)
    assert app.session_state["example_request"] != previous_example
