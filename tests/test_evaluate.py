import json
from pathlib import Path

import pytest

from fixit.classifier import evaluate
from fixit.classifier.data import dataset_fingerprint


def test_evaluate_refuses_when_dataset_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "training_info.json"
    info.write_text(json.dumps({"dataset_sha256": "0" * 64}), encoding="utf-8")
    monkeypatch.setattr(evaluate, "TRAINING_INFO_PATH", info)
    with pytest.raises(RuntimeError, match="changed after training"):
        evaluate.check_dataset_unchanged()


def test_evaluate_accepts_unchanged_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "training_info.json"
    info.write_text(json.dumps({"dataset_sha256": dataset_fingerprint()}), encoding="utf-8")
    monkeypatch.setattr(evaluate, "TRAINING_INFO_PATH", info)
    evaluate.check_dataset_unchanged()
