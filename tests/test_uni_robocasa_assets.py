"""Exercise the optional kitchen installer without a simulator or network."""

import hashlib
import io
import urllib.request
import zipfile

import pytest

from pyrualean.robocasa_assets import download, prepare


@pytest.fixture
def checkout(tmp_path):
    base = tmp_path / "robocasa/models/assets"
    base.mkdir(parents=True)
    (tmp_path / "robocasa/__init__.py").touch()
    return base


def asset(cache, name, member, destination=""):
    path = cache / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, b"data")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(name=name, destination=destination, sha256=digest)


@pytest.mark.parametrize("filename", ["lightwheel.zip", "objects.zip"])
def test_objects_install_and_reuse(tmp_path, checkout, filename):
    item = asset(tmp_path, "objects", "lightwheel/item.obj", "objects")
    (tmp_path / "objects.zip").rename(tmp_path / filename)
    for _ in range(2):
        prepare(tmp_path, tmp_path, [item])
    target = checkout / "objects/lightwheel/item.obj"
    assert target.read_bytes() == b"data"
    target.write_bytes(b"local changes")
    with pytest.raises(FileExistsError):
        prepare(tmp_path, tmp_path, [item])
    assert target.read_bytes() == b"local changes"


def test_corrupt_cache_stops_before_extraction(tmp_path, checkout):
    first = asset(tmp_path, "textures", "tile")
    second = asset(tmp_path, "fixtures", "door")
    (tmp_path / "fixtures.zip").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(tmp_path, tmp_path, [first, second])
    assert not (checkout / "tile").exists()


def test_zip_escape(tmp_path, checkout):
    item = asset(tmp_path, "fixtures", "../escape")
    with pytest.raises(ValueError, match="Unsafe archive"):
        prepare(tmp_path, tmp_path, [item])
    assert not (checkout.parent / "escape").exists()


@pytest.mark.parametrize("status", [206, 200])
def test_resume_checks_range(tmp_path, monkeypatch, status):
    part = tmp_path / "data.zip.part"
    part.write_bytes(b"abc")

    def fetch(request, timeout):
        assert request.get_header("Range") == "bytes=3-5"
        response = io.BytesIO(b"def")
        response.status = status
        response.headers = {"Content-Range": "bytes 3-5/6"}
        return response

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    if status == 206:
        download("https://example.org/data", part, 6)
        assert part.read_bytes() == b"abcdef"
    else:
        with pytest.raises(ValueError, match="Content-Range"):
            download("https://example.org/data", part, 6)
        assert part.read_bytes() == b"abc"
