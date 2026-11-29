import pytest

pytestmark = pytest.mark.skip(reason="Model not trained yet")


def test_empty_input_is_rejected() -> None:
    ...


def test_clear_requests_are_classified() -> None:
    ...


def test_ambiguous_request_asks_for_details() -> None:
    ...
