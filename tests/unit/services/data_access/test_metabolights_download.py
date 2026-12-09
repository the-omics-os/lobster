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
