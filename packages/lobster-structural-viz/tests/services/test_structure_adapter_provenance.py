"""The protein structure adapter writes its record into the provenance dict."""

from pathlib import Path

import anndata as ad
import numpy as np

from lobster.core.adapters.protein_structure_adapter import ProteinStructureAdapter

CRAMBIN = Path(__file__).parents[1] / "fixtures" / "recorded" / "1CRN.pdb"


def test_from_source_records_the_adapter():
    adata = ProteinStructureAdapter().from_source(CRAMBIN, pdb_id="1CRN")
    assert adata.n_obs == 327  # crambin: 327 atoms in model 1
    assert adata.uns["provenance"]["adapter"]["name"] == "ProteinStructureAdapter"


def test_a_legacy_provenance_list_is_kept_beside_the_record():
    adata = ad.AnnData(np.zeros((2, 3)))
    adata.uns["provenance"] = [{"adapter": "older"}]
    ProteinStructureAdapter().add_provenance(adata, {"file": "x.pdb"}, {})
    assert adata.uns["provenance"]["adapter_records"] == [{"adapter": "older"}]
    assert adata.uns["provenance"]["adapter"]["source"] == {"file": "x.pdb"}
