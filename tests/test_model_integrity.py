from pathlib import Path

import joblib
import pytest

from model_artifact import ModelIntegrityError, load_model, verified_bytes, write_manifest


def test_only_verified_local_model_bytes_are_loaded(tmp_path: Path):
    model = tmp_path / "fixture.joblib"
    joblib.dump({"fixture": True}, model)
    with pytest.raises(ModelIntegrityError, match="manifest"):
        load_model(model)
    assert len(write_manifest(model)) == 64
    assert load_model(model) == {"fixture": True}
    model.write_bytes(b"modified bytes")
    with pytest.raises(ModelIntegrityError, match="SHA-256"):
        verified_bytes(model)
