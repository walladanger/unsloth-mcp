"""online.py: Unsloth's Hugging Face GGUFs, grouped into quants, planned and downloaded.

No network: Hugging Face is faked with httpx.MockTransport.
"""

import hashlib
import json

import httpx
import pytest

from unsloth_mcp import online

BODY_A = b"a" * 3000
BODY_B = b"b" * 2000
SIBLINGS = [
    {"rfilename": "README.md", "size": 10},
    {"rfilename": "Tiny-8B-Q4_K_M.gguf", "size": 500, "lfs": {"sha256": "0" * 64}},
    {"rfilename": "mmproj-F16.gguf", "size": 99},
    {"rfilename": "UD-Q8_K_XL/Tiny-8B-UD-Q8_K_XL-00002-of-00002.gguf", "size": len(BODY_B),
     "lfs": {"sha256": hashlib.sha256(BODY_B).hexdigest()}},
    {"rfilename": "UD-Q8_K_XL/Tiny-8B-UD-Q8_K_XL-00001-of-00002.gguf", "size": len(BODY_A),
     "lfs": {"sha256": hashlib.sha256(BODY_A).hexdigest()}},
    {"rfilename": "MTP/mtp-Tiny-8B-Q8_0.gguf", "size": 40},
]
FILES = {"UD-Q8_K_XL/Tiny-8B-UD-Q8_K_XL-00001-of-00002.gguf": BODY_A,
         "UD-Q8_K_XL/Tiny-8B-UD-Q8_K_XL-00002-of-00002.gguf": BODY_B}
REPO = "unsloth/Tiny-8B-GGUF"


def fake_hf(requests=None):
    def handle(req: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(req)
        path = req.url.path
        if path == "/api/models":
            return httpx.Response(200, json=[{"id": REPO, "downloads": 5}, {"id": "unsloth/Big-GGUF", "downloads": 9}])
        if path == f"/api/models/{REPO}":
            return httpx.Response(200, json={"siblings": SIBLINGS})
        prefix = f"/{REPO}/resolve/main/"
        if path.startswith(prefix):
            body = FILES[path[len(prefix):]]
            rng = req.headers.get("range")
            if rng:
                start = int(rng.split("=")[1].rstrip("-"))
                return httpx.Response(206, content=body[start:])
            return httpx.Response(200, content=body)
        return httpx.Response(404)
    return httpx.MockTransport(handle)


@pytest.fixture(autouse=True)
def hf(monkeypatch):
    """Every Hugging Face call in online.py goes to the fake."""
    online._cache.clear()
    real = httpx.Client
    monkeypatch.setattr(online.httpx, "Client",
                        lambda *a, transport=None, **kw: real(transport=transport or fake_hf(),
                                                              follow_redirects=True))
    yield
    online._cache.clear()


def test_files_are_grouped_into_quants():
    qs = {q.quant: q for q in online.quants_from_siblings(REPO, SIBLINGS)}
    assert set(qs) == {"Q4_K_M", "UD-Q8_K_XL", "mtp-Tiny-8B-Q8_0"}  # mmproj and README left out
    ud = qs["UD-Q8_K_XL"]
    assert ud.size == 5000 and [f["path"].rsplit("-", 3)[1] for f in ud.files] == ["00001", "00002"]
    assert qs["mtp-Tiny-8B-Q8_0"].helper and not ud.helper


def test_search_and_repo_rules():
    assert [r["repo"] for r in online.search("tiny")] == ["unsloth/Big-GGUF", REPO]
    assert online.check_repo(REPO, ["unsloth"]) == REPO
    with pytest.raises(ValueError, match="Only models from unsloth"):
        online.check_repo("someone/Model-GGUF", ["unsloth"])
    for bad in ("unsloth/../x", "unsloth", "https://evil/x", "unsloth/a/b"):
        with pytest.raises(ValueError):
            online.check_repo(bad, ["unsloth"])


def test_plan_downloads_nothing_and_checks_the_folder(tmp_path):
    folder = str(tmp_path / "Models")
    plan = online.plan_download(REPO, "ud-q8_k_xl", folder, [folder])
    assert plan["size_bytes"] == 5000 and plan["to_download_gb"] == 0.0 and plan["disk_ok"]
    assert plan["dest_dir"].endswith("Tiny-8B-GGUF")
    assert plan["first_file"].endswith("Tiny-8B-UD-Q8_K_XL-00001-of-00002.gguf")
    assert not (tmp_path / "Models").exists()  # planning writes nothing
    with pytest.raises(ValueError, match="one of your model folders"):
        online.plan_download(REPO, "Q4_K_M", str(tmp_path / "elsewhere"), [folder])
    with pytest.raises(ValueError, match="no quant"):
        online.plan_download(REPO, "Q2_K", folder, [folder])


def test_download_needs_the_confirmed_size_then_verifies_and_resumes(tmp_path):
    folder = str(tmp_path / "Models")
    plan = online.plan_download(REPO, "UD-Q8_K_XL", folder, [folder])
    d = online.Downloader()
    with pytest.raises(ValueError, match="does not match"):
        d.start(plan, confirm_bytes=123)
    assert d.status() == {"state": "idle"}

    # a partial first file from an earlier, stopped download is resumed with a Range request
    dest = tmp_path / "Models" / "Tiny-8B-GGUF" / "UD-Q8_K_XL"
    dest.mkdir(parents=True)
    (dest / "Tiny-8B-UD-Q8_K_XL-00001-of-00002.gguf.part").write_bytes(BODY_A[:1000])
    seen = []
    d.start(plan, plan["size_bytes"],
            client_factory=lambda: httpx.Client(transport=fake_hf(seen), follow_redirects=True))
    d.wait(10)
    st = d.status()
    assert st["state"] == "done", st
    assert (dest / "Tiny-8B-UD-Q8_K_XL-00001-of-00002.gguf").read_bytes() == BODY_A
    assert (dest / "Tiny-8B-UD-Q8_K_XL-00002-of-00002.gguf").read_bytes() == BODY_B
    assert not list(dest.glob("*.part"))
    assert seen[0].headers["range"] == "bytes=1000-"
    # the downloaded model is what the local scan finds
    from unsloth_mcp.models import scan_model_dirs
    assert [m.name for m in scan_model_dirs([folder])] == ["Tiny-8B-UD-Q8_K_XL"]
    # and planning it again shows nothing left to fetch
    again = online.plan_download(REPO, "UD-Q8_K_XL", folder, [folder])
    assert again["to_download_gb"] == 0 and again["already_have_gb"] == 0.0 and again["size_bytes"] == 5000


def test_a_bad_checksum_fails_and_deletes_the_file(tmp_path):
    folder = str(tmp_path / "Models")
    plan = online.plan_download(REPO, "UD-Q8_K_XL", folder, [folder])
    plan["file_list"][0] = {**plan["file_list"][0], "sha256": "f" * 64}
    d = online.Downloader()
    d.start(plan, plan["size_bytes"])
    d.wait(10)
    st = d.status()
    assert st["state"] == "failed" and "checksum" in st["error"]
    assert not list((tmp_path / "Models").rglob("*.gguf*"))


def test_no_disk_space_refuses(tmp_path):
    folder = str(tmp_path)
    plan = online.plan_download(REPO, "UD-Q8_K_XL", folder, [folder])
    plan = {**plan, "disk_ok": False}
    with pytest.raises(ValueError, match="Not enough free space"):
        online.Downloader().start(plan, plan["size_bytes"])


def test_plan_is_plain_json(tmp_path):
    folder = str(tmp_path)
    json.dumps(online.plan_download(REPO, "Q4_K_M", folder, [folder]))
