"""Both services answer the expression-matrix validity question the same way."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from lobster.services.data_access.geo.matrix_parsing import MatrixParser
from lobster.services.data_management.concatenation_service import ConcatenationService

CASES = [
    pytest.param(pd.DataFrame(np.arange(12).reshape(3, 4)), True, id="integer-counts"),
    pytest.param(pd.DataFrame([[-1.0, 2.0], [3.0, 4.0]]), True, id="negative-value"),
    pytest.param(pd.DataFrame([["a", "b"], ["c", "d"]]), False, id="text"),
    pytest.param([1, 2, 3], False, id="not-a-frame"),
    pytest.param(pd.DataFrame(np.zeros((999, 999))), True, id="just-under-a-million"),
]


@pytest.mark.parametrize(("matrix", "expected"), CASES)
def test_both_checks_agree(matrix, expected, tmp_path):
    data_manager = Mock()
    data_manager.cache_dir = tmp_path
    data_manager.console = Mock()
    data_manager.list_modalities.return_value = []
    service = ConcatenationService(data_manager)
    parser = MatrixParser(Mock())

    assert service._is_valid_expression_matrix(matrix) is expected
    assert parser._is_valid_expression_matrix(matrix) is expected
