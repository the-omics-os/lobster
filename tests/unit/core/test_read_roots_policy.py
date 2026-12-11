"""session_inputs.resolve with LOBSTER_READ_ROOTS: the folders an import tool may read.

Unset or blank, resolve() behaves as before. Set, a read path must lie in the
workspace or a listed root (after links are followed), outside /proc, /sys and
/dev, with no dot name below the root.
"""

import os
from types import SimpleNamespace

import pytest

from lobster.core import session_inputs
from lobster.core.session_inputs import ReadPathRefused, ReadRootsMisconfigured

ENV = "LOBSTER_READ_ROOTS"


@pytest.fixture
def places(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    cwd = tmp_path / "cwd"
    uploads = tmp_path / "uploads"
    outside = tmp_path / "outside"
    for folder in (ws, cwd, uploads, outside):
        folder.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv(ENV, raising=False)
    return SimpleNamespace(
        dm=SimpleNamespace(workspace_path=ws),
        ws=ws,
        cwd=cwd,
        uploads=uploads,
        outside=outside,
        tmp=tmp_path,
    )


def _on(monkeypatch, *roots):
    monkeypatch.setenv(ENV, os.pathsep.join(str(root) for root in roots))


def _refused(dm, path):
    with pytest.raises(ReadPathRefused) as caught:
        session_inputs.resolve(dm, path)
    assert isinstance(caught.value, ValueError)
    return str(caught.value)


# (a) flag unset or blank: today's behaviour


@pytest.mark.parametrize("value", [None, "", "  "])
def test_off_resolves_as_before(places, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(ENV, value)
    p = places
    (p.ws / "in_ws.csv").write_text("x")
    (p.cwd / "in_cwd.csv").write_text("x")
    (p.ws / ".env").write_text("x")
    absolute = str(p.outside / "elsewhere.csv")
    assert session_inputs.resolve(p.dm, "in_ws.csv") == str(p.ws / "in_ws.csv")
    assert session_inputs.resolve(p.dm, "in_cwd.csv") == "in_cwd.csv"
    assert session_inputs.resolve(p.dm, "missing.csv") == str(p.ws / "missing.csv")
    assert session_inputs.resolve(p.dm, ".env") == str(p.ws / ".env")
    assert session_inputs.resolve(p.dm, absolute) == absolute
    assert session_inputs.resolve(p.dm, "/proc/self/environ") == "/proc/self/environ"
    assert session_inputs.resolve(p.dm, "") == ""
    assert session_inputs.resolve(p.dm, None) is None


# (b) allowed reads


def test_on_allows_an_upload_file_and_a_workspace_file(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    (p.uploads / "counts.csv").write_text("x")
    (p.ws / "counts.csv").write_text("x")
    upload = str(p.uploads / "counts.csv")
    assert session_inputs.resolve(p.dm, upload) == upload
    assert session_inputs.resolve(p.dm, "counts.csv") == str(p.ws / "counts.csv")
    # a name not found anywhere still names the workspace path
    assert session_inputs.resolve(p.dm, "missing.csv") == str(p.ws / "missing.csv")
    assert session_inputs.resolve(p.dm, "") == ""
    assert session_inputs.resolve(p.dm, None) is None


# (c) a link inside the workspace cannot walk out


def test_on_refuses_a_workspace_link_to_a_file_outside(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    target = p.outside / "secret.csv"
    target.write_text("x")
    (p.ws / "link.csv").symlink_to(target)
    message = _refused(p.dm, "link.csv")
    assert os.path.realpath(target) not in message
    assert str(target) not in message


# (d) .. escapes


def test_on_refuses_dotdot_escapes(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    (p.tmp / "outside.txt").write_text("x")
    _refused(p.dm, "../outside.txt")
    _refused(p.dm, "../never_there.txt")
    _refused(p.dm, str(p.uploads / ".." / "outside.txt"))


# (e) /proc, /sys and /dev are always refused while on


@pytest.mark.parametrize(
    "path", ["/proc/self/environ", "/dev/null", "/sys/kernel/notes", "/proc"]
)
def test_on_refuses_system_folders(places, monkeypatch, path):
    p = places
    _on(monkeypatch, p.uploads)
    _refused(p.dm, path)
    _on(monkeypatch, p.uploads, "/proc", "/sys", "/dev")
    _refused(p.dm, path)
    _on(monkeypatch, "/")
    _refused(p.dm, path)


# (f) dot names below a root


def test_on_refuses_dot_names_below_the_root(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    (p.ws / ".env").write_text("x")
    (p.ws / ".lobster" / "spill").mkdir(parents=True)
    (p.ws / ".lobster" / "spill" / "x.h5ad").write_text("x")
    (p.uploads / ".hidden").mkdir()
    (p.uploads / ".hidden" / "x.csv").write_text("x")
    _refused(p.dm, ".env")
    _refused(p.dm, ".lobster/spill/x.h5ad")
    _refused(p.dm, str(p.ws / ".env"))
    _refused(p.dm, str(p.uploads / ".hidden" / "x.csv"))


def test_on_allows_a_root_whose_own_path_holds_a_dot_name(places, monkeypatch):
    p = places
    dotted = p.tmp / ".uploads"
    (dotted / "run1").mkdir(parents=True)
    (dotted / "run1" / "x.csv").write_text("x")
    _on(monkeypatch, dotted)
    inside = str(dotted / "run1" / "x.csv")
    assert session_inputs.resolve(p.dm, inside) == inside
    (dotted / ".cache").mkdir()
    _refused(p.dm, str(dotted / ".cache" / "x.csv"))


# (g) a working-directory file outside the roots


def test_on_refuses_a_name_found_only_in_the_working_directory(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    (p.cwd / "only_here.csv").write_text("x")
    _refused(p.dm, "only_here.csv")


def test_on_without_a_workspace_reads_only_the_listed_roots(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    dm = SimpleNamespace()
    (p.uploads / "a.csv").write_text("x")
    (p.cwd / "b.csv").write_text("x")
    assert session_inputs.resolve(dm, str(p.uploads / "a.csv")) == str(
        p.uploads / "a.csv"
    )
    _refused(dm, "b.csv")
    _refused(dm, str(p.ws / "c.csv"))


# (h) a root that is itself a link


def test_on_a_linked_root_allows_files_in_the_real_folder(places, monkeypatch):
    p = places
    real = p.tmp / "real_uploads"
    real.mkdir()
    (real / "x.csv").write_text("x")
    link = p.tmp / "uploads_link"
    link.symlink_to(real, target_is_directory=True)
    _on(monkeypatch, link)
    assert session_inputs.resolve(p.dm, str(real / "x.csv")) == str(real / "x.csv")
    assert session_inputs.resolve(p.dm, str(link / "x.csv")) == str(link / "x.csv")


# (i) a bad root list is a configuration refusal


@pytest.mark.parametrize(
    "value",
    [
        "relative/dir",
        "/a" + os.pathsep + os.pathsep + "/b",
        "/a" + os.pathsep,
        os.pathsep + "/a",
        "/a" + os.pathsep + "   ",
    ],
)
def test_on_a_bad_root_list_refuses_every_read(places, monkeypatch, value):
    p = places
    monkeypatch.setenv(ENV, value)
    (p.ws / "counts.csv").write_text("x")
    with pytest.raises(ReadRootsMisconfigured) as caught:
        session_inputs.resolve(p.dm, "counts.csv")
    assert isinstance(caught.value, ValueError)
    assert not isinstance(caught.value, ReadPathRefused)


# (j) a root itself, such as a 10X folder


def test_on_allows_the_root_folder_itself(places, monkeypatch):
    p = places
    tenx = p.tmp / "tenx"
    tenx.mkdir()
    _on(monkeypatch, p.uploads, tenx)
    assert session_inputs.resolve(p.dm, str(tenx)) == str(tenx)
    assert session_inputs.resolve(p.dm, str(p.uploads)) == str(p.uploads)
    assert session_inputs.resolve(p.dm, str(p.ws)) == str(p.ws)


# (k) the message names the given path only


def test_the_refusal_names_the_given_path_not_its_real_path(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    (p.outside / "secret.csv").write_text("x")
    given = str(p.uploads / ".." / "outside" / "secret.csv")
    message = _refused(p.dm, given)
    assert f"'{given}'" in message
    assert os.path.realpath(given) not in message
    assert str(p.ws) not in message  # no root list
    (p.ws / "link.csv").symlink_to(p.outside / "secret.csv")
    message = _refused(p.dm, "link.csv")
    assert "'link.csv'" in message
    assert os.path.realpath(p.outside / "secret.csv") not in message


def test_the_refusal_echoes_a_printable_and_short_path(places, monkeypatch):
    p = places
    _on(monkeypatch, p.uploads)
    message = _refused(p.dm, "/etc/pass\x1b[2Jwd\n\rx\x00y")
    assert "'/etc/pass[2Jwdxy'" in message
    for ch in "\x1b\n\r\x00":
        assert ch not in message
    long_path = "/elsewhere/" + "a" * 500
    message = _refused(p.dm, long_path)
    assert ("'/elsewhere/" + "a" * 188 + "…'") in message
    assert "a" * 190 not in message
