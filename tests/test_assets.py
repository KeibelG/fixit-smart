from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "app" / "assets"


def test_stylesheet_has_no_angle_brackets() -> None:
    """Streamlit's HTML sanitizer silently drops a <style> block whose text contains "<"."""
    assert "<" not in (ASSETS / "styles.css").read_text(encoding="utf-8")


def test_stylesheet_has_no_em_dash() -> None:
    assert "\u2014" not in (ASSETS / "styles.css").read_text(encoding="utf-8")
