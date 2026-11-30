"""The path shown for a saved file is where the user finds it.

30 Nov 2026, live session: a tool said "Saved to: <name>.h5ad", the reply said
"data/<name>.h5ad", and the file was in .lobster_workspace/data/. A path shown
for a file Lobster wrote is relative to the folder the user works in (a
project's folder for its .lobster_workspace), else absolute.
"""

from pathlib import Path

import anndata as ad
import numpy as np

from lobster.core.runtime.data_manager import DataManagerV2
from lobster.core.runtime.workspace import WORKSPACE_FOLDER_NAME, file_root


def _saved(workspace, path):
    dm = DataManagerV2(workspace_path=workspace, auto_scan=False)
    dm.store_modality(
        name="cells", adata=ad.AnnData(X=np.ones((3, 2), dtype=np.float32))
    )
    dm.save_modality("cells", path)
    return dm.shown_path(path)


def test_a_saved_file_is_named_from_the_project_folder(tmp_path):
    shown = _saved(tmp_path / WORKSPACE_FOLDER_NAME, "cells_marked.h5ad")

    assert shown == ".lobster_workspace/data/cells_marked.h5ad"
    assert (tmp_path / shown).is_file()


def test_a_workspace_of_its_own_names_files_from_itself(tmp_path):
    shown = _saved(tmp_path / "ws", "cells.h5ad")

    assert shown == "data/cells.h5ad"
    assert (tmp_path / "ws" / shown).is_file()


def test_a_file_outside_the_folder_keeps_its_absolute_path(tmp_path):
    outside = tmp_path / "elsewhere" / "cells.h5ad"

    shown = _saved(tmp_path / "project" / WORKSPACE_FOLDER_NAME, outside)

    assert Path(shown).is_absolute()
    assert Path(shown).resolve() == outside.resolve()
    assert outside.is_file()


def test_a_project_workspace_names_files_from_the_project(tmp_path):
    assert file_root(tmp_path / WORKSPACE_FOLDER_NAME) == tmp_path.resolve()
    assert file_root(tmp_path / "ws") == (tmp_path / "ws").resolve()
