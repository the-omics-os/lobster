"""export_for_ml_framework exports the format it names, or refuses."""

import pytest

AGENT = "machine_learning_expert"


def test_service_refuses_without_torch(make_class, tmp_path):
    import sys

    from lobster.services.ml.ml_preparation_service import MLPreparationService

    original = sys.modules.get("torch")
    sys.modules["torch"] = None
    try:
        with pytest.raises(ImportError, match=r"lobster-ml\[ml\]"):
            MLPreparationService().export_for_ml_framework(
                make_class(n=30, p=5),
                modality_name="cls",
                output_dir=tmp_path,
                framework="pytorch",
            )
    finally:
        if original is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = original
