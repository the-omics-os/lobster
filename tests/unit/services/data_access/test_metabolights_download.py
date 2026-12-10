"""MetaboLights file downloads must never save a web page as a data file."""

from unittest.mock import Mock

import pytest
import requests

from lobster.services.data_access import metabolights_download_service as mod
from lobster.services.data_access.metabolights_download_service import (
    MetaboLightsDownloadService,
)

HTML = b'<!doctype html><html lang="en"><head><title>MetaboLights</title>'
DATA = b"Source Name\tCharacteristics[Organism]\nADG10003u\tHomo sapiens\n"
WS = "https://www.ebi.ac.uk/metabolights/ws/studies/MTBLS1/download?file=s_MTBLS1.txt"
FTP = (
    "https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/"
    "MTBLS1/s_MTBLS1.txt"
)


def _response(status=200, body=DATA, content_type="application/octet-stream"):
    response = Mock()
    response.status_code = status
    response.headers = {"Content-Type": content_type}
    response.iter_content.return_value = [body[:10], body[10:]]

    def raise_for_status():
        if status >= 400:
            raise requests.exceptions.HTTPError(f"{status}", response=response)

    response.raise_for_status = raise_for_status
    return response


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    dm = Mock()
    dm.workspace_path = tmp_path
    return MetaboLightsDownloadService(dm)


def _serve(service, responses):
    """Answer each URL from ``responses``; anything else is a 404."""
    urls = []

    def get(url, **kwargs):
        urls.append(url)
        return responses.get(url, _response(404, b'{"err": "Not Found"}'))

    service.session.get = get
    return urls


def _download(service, tmp_path):
    return service._download_file(
        "MTBLS1", {"filename": "s_MTBLS1.txt", "directory": False}, tmp_path
    )


def test_study_download_then_public_ftp_are_the_sources(service, tmp_path):
    urls = _serve(service, {})
    assert _download(service, tmp_path) is None
    assert urls[:2] == [WS, FTP]
    assert not any("/files/" in url for url in urls)  # serves the web app


def test_an_html_page_is_refused_and_the_next_source_used(service, tmp_path):
    _serve(
        service, {WS: _response(body=HTML, content_type="text/html"), FTP: _response()}
    )
    path = _download(service, tmp_path)
    assert path.read_bytes() == DATA


def test_an_html_body_is_refused_whatever_its_content_type(service, tmp_path):
    _serve(
        service, {WS: _response(body=b"\n  <!DOCTYPE html>\n<html>"), FTP: _response()}
    )
    path = _download(service, tmp_path)
    assert path.read_bytes() == DATA


def test_a_forbidden_source_moves_to_the_next(service, tmp_path):
    urls = _serve(
        service, {WS: _response(403, b'{"err": "Forbidden"}'), FTP: _response()}
    )
    assert _download(service, tmp_path).read_bytes() == DATA
    assert urls == [WS, FTP]  # no wait and no second round


def test_only_html_everywhere_leaves_no_file(service, tmp_path):
    page = _response(body=HTML, content_type="text/html; charset=utf-8")
    _serve(service, {WS: page, FTP: page})
    assert _download(service, tmp_path) is None
    assert not (tmp_path / "s_MTBLS1.txt").exists()


def test_an_html_file_left_by_an_earlier_run_is_downloaded_again(service, tmp_path):
    (tmp_path / "s_MTBLS1.txt").write_bytes(HTML)
    _serve(service, {WS: _response()})
    assert _download(service, tmp_path).read_bytes() == DATA


def test_a_good_existing_file_is_reused(service, tmp_path):
    (tmp_path / "s_MTBLS1.txt").write_bytes(DATA)
    urls = _serve(service, {})
    assert _download(service, tmp_path).read_bytes() == DATA
    assert urls == []


def test_exported_code_does_not_read_the_web_app_url(service):
    step = service._create_download_ir("MTBLS1", "MAF_FIRST", {})
    assert "/metabolights/{dataset_id}/files/" not in step.code_template


# A MAF and a sample file shaped like MTBLS1's: identifiers often empty, the
# samples as numeric columns after the annotations.
MAF_ANNOTATIONS = [
    "database_identifier",
    "chemical_formula",
    "smiles",
    "inchi",
    "metabolite_identification",
    "chemical_shift",
    "multiplicity",
    "taxid",
    "species",
    "database",
    "database_version",
    "reliability",
    "uri",
    "search_engine",
    "search_engine_score",
    "smallmolecule_abundance_sub",
    "smallmolecule_abundance_stdev_sub",
    "smallmolecule_abundance_std_error_sub",
]
SAMPLES = ["ADG10003u_007", "ADG10003u_008", "ADG19007u_192"]


def _maf(tmp_path, identification=True):
    columns = list(MAF_ANNOTATIONS)
    if not identification:
        columns.remove("metabolite_identification")
    rows = []
    for i, (ident, chebi) in enumerate(
        [("", ""), ("Citrate", "CHEBI:30769"), ("", "")]
    ):
        values = dict.fromkeys(columns, "")
        values["database_identifier"] = chebi
        values["chemical_shift"] = f"[0.{i}0 .. 0.{i}4]"
        if identification:
            values["metabolite_identification"] = ident
        rows.append([values[c] for c in columns] + ["0.0108", "0.0031", "0"])
    lines = ["\t".join(columns + SAMPLES)] + ["\t".join(r) for r in rows]
    path = tmp_path / "m_MTBLS1_metabolite_profiling_NMR_spectroscopy_v2_maf.tsv"
    path.write_text("\n".join(lines) + "\n")
    return path


def _sample_file(tmp_path):
    header = [
        "Source Name",
        "Characteristics[Organism]",
        "Term Source REF",
        "Term Accession Number",
        "Protocol REF",
        "Sample Name",
        "Factor Value[Gender]",
        "Term Source REF",
        "Term Accession Number",
    ]
    rows = [
        [
            s.split("_")[0],
            "Homo sapiens",
            "NCBITaxon",
            "",
            "Sample collection",
            s,
            g,
            "",
            "",
        ]
        for s, g in zip(SAMPLES, ["Male", "Male", "Female"])
    ]
    path = tmp_path / "s_MTBLS1.txt"
    path.write_text("\n".join("\t".join(r) for r in [header] + rows) + "\n")
    return path


def test_a_maf_with_empty_identifications_parses(service, tmp_path):
    adata = service._parse_maf_to_anndata(
        [_maf(tmp_path), _sample_file(tmp_path)], "MTBLS1"
    )
    assert adata.shape == (3, 3)
    assert list(adata.obs_names) == SAMPLES
    assert list(adata.var_names) == ["metabolite_0", "Citrate", "metabolite_2"]
    assert list(adata.obs["Factor Value[Gender]"]) == ["Male", "Male", "Female"]


def test_a_maf_without_identification_names_by_database_id(service, tmp_path):
    adata = service._parse_maf_to_anndata(
        [_maf(tmp_path, identification=False)], "MTBLS1"
    )
    assert list(adata.var_names) == ["metabolite_0", "CHEBI:30769", "metabolite_2"]


def test_a_part_file_is_removed_when_the_download_is_interrupted(service, tmp_path):
    response = _response()
    response.iter_content.side_effect = KeyboardInterrupt
    _serve(service, {WS: response})
    with pytest.raises(KeyboardInterrupt):
        _download(service, tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "filename,directory,expected",
    [
        ("s_MTBLS1.txt", False, WS),
        ("m_MTBLS1_maf.tsv", "", WS.replace("s_MTBLS1.txt", "m_MTBLS1_maf.tsv")),
        (
            "ADG10003u_007.mzML",
            "FILES",
            FTP.replace("s_MTBLS1.txt", "FILES/ADG10003u_007.mzML"),
        ),
    ],
)
def test_queue_urls_are_the_ones_the_downloader_uses(filename, directory, expected):
    from lobster.services.data_access.metabolights_queue_preparer import (
        MetaboLightsQueuePreparer,
    )

    listing = Mock()
    listing.json.return_value = {
        "study": [{"file": filename, "directory": directory, "type": "x"}]
    }
    preparer = MetaboLightsQueuePreparer.__new__(MetaboLightsQueuePreparer)
    preparer._session = Mock()
    preparer._session.get.return_value = listing
    result = preparer.extract_download_urls("MTBLS1")
    urls = [f.url for f in result.get_all_files()]
    assert urls == [expected]
    assert expected in mod.metabolights_file_urls("MTBLS1", filename, directory)
