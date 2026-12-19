"""Private trial controls. No public link, scanner subprocess or hosted calls."""
import io
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from legal_ai.app import create_app
from legal_ai.pilot import Meter, Pilot
from legal_ai.pilot_upload import validate
from legal_ai.pilot_vault import Vault

HOST = "trial.trycloudflare.com"
URL = "https://" + HOST


def vault(root):
    # DPAPI exists only on Windows. These tests check the encryption, not the key wrapping.
    return Vault(root, wrap=lambda key: key, unwrap=lambda key: key)


@pytest.fixture
def trial(tmp_path):
    gate = Pilot(tmp_path, HOST, scanner=lambda _: None, vault=vault(tmp_path))
    with TestClient(create_app(pilot=gate), base_url=URL, headers={
            "x-forwarded-proto": "https", "origin": URL, "x-workspace": "1"}) as c:
        yield c, gate


def request_login(c, gate):
    response = c.post("/api/login", json={"name": "lawyer", "password": gate.password})
    assert response.status_code == 200
    cookie = response.headers["set-cookie"].lower()
    assert "secure" in cookie and "httponly" in cookie and "samesite=strict" in cookie
    return response.json()["code"]


def test_host_must_approve_and_can_revoke(trial):
    c, gate = trial
    assert c.get("/api/setup").json() is False
    assert c.get("/api/reachable").json() == gate.proof
    auth = {"name": "lawyer", "password": gate.password}
    assert c.post("/api/login", json={**auth, "create": True}).status_code == 401
    assert c.post("/api/login", json=auth, headers={"Origin": "https://other.example"}).status_code == 403
    assert c.get("/api/setup", headers={"Host": "localhost"}).status_code == 403
    assert c.get("/api/setup", headers={"X-Forwarded-Proto": "http"}).status_code == 403
    code = request_login(c, gate)
    assert c.get("/api/setup").json() == {"pending":code}
    assert not gate.approve("wrong")
    assert c.get("/api/cases").status_code == 401
    assert gate.approve(code)
    assert not gate.approve(code)
    assert c.get("/api/cases").json()["cases"] == []
    assert c.get("/api/usage").json()["budget"] == 10_000_000
    assert c.post("/api/login", json=auth).status_code == 409
    gate.revoke()
    assert c.get("/api/cases").status_code == 403
    assert c.post("/api/login", json=auth).status_code == 403


def test_expiry_and_limits(trial):
    c, gate = trial
    code = request_login(c, gate)
    gate.expires = 0
    assert not gate.approve(code)
    assert gate.approve(request_login(c, gate))
    for _ in range(3):
        assert c.post("/api/cases", json={"title": "test"}).status_code == 200
    assert c.post("/api/cases", json={"title": "test"}).status_code == 429
    gate.expires = 0
    assert c.get("/api/cases").status_code == 401
    for _ in range(4):
        assert c.post("/api/login", json={"name": "lawyer", "password": "different pass"}).status_code == 401
    assert c.post("/api/login", json={}).status_code == 429


def test_uploaded_bytes_fail_closed(trial):
    c, gate = trial
    assert gate.approve(request_login(c, gate))
    cid = c.post("/api/cases", json={"title": "Fictional"}).json()
    url = f"/api/cases/{cid}/documents"
    assert c.post(url, files={"file": ("exam.pdf", b"unrecognised")}).status_code == 422
    assert c.post(url, files={"file": ("exam.txt", b"Test")}).is_success
    assert len(list((gate.root / "workspace" / cid).rglob("sealed"))) == 1
    assert not list(gate.root.rglob("exam.txt"))
    assert c.post(url, files={"file": ("EXAM.TXT", b"Test")}).status_code == 409
    assert c.post(url, content=b"z"*600000).status_code == 415
    assert c.post(f"/api/cases/{cid}/messages", json={"text":"z"*600000}).status_code == 413
    gate.scanner = lambda _: (_ for _ in ()).throw(OSError("test private scanner error"))
    failure = c.post(url, files={"file": ("blocked.txt", b"Test")})
    assert failure.status_code == 422 and "private scanner" not in failure.text
    assert not list(gate.root.rglob("blocked.txt"))
    assert not list(gate.root.rglob("upload.txt"))
    assert c.post(f"/api/cases/{cid}/messages", json={"text":" "}).status_code == 422
    assert c.post("/api/logout").is_success
    assert c.get(f"/api/cases/{cid}").status_code == 401


def test_office_intake():
    import docx
    import fitz
    from PIL import Image
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("word/document.xml", b"test")
        archive.writestr("word/vbaProject.bin", b"test")
    with pytest.raises(ValueError):
        validate(payload.getvalue(), ".docx")
    plain = io.BytesIO()
    doc = docx.Document()
    doc.add_paragraph("Notice")
    doc.save(plain)
    validate(plain.getvalue(), ".docx")
    with fitz.open() as pdf:
        pdf.new_page()
        validate(pdf.tobytes(), ".pdf")
    image = io.BytesIO()
    Image.new("RGB", (20,20)).save(image,format="PNG")
    validate(image.getvalue(), ".png")
    with pytest.raises(ValueError):
        validate(image.getvalue(), ".jpg")


def test_meter_fail_closed_and_restart(tmp_path):
    path = tmp_path / "meter.sqlite"
    meter = Meter(path)
    reply = {"raw": SimpleNamespace(usage_metadata={"input_tokens": 1000, "output_tokens": 500})}
    assert meter.invoke(lambda: reply, 32000) == reply
    assert meter.status()["cost"] == 15_000
    with pytest.raises(TimeoutError):
        meter.invoke(lambda: (_ for _ in ()).throw(TimeoutError()), 32000)
    after = Meter(path)
    with pytest.raises(RuntimeError, match="budget"):
        after.invoke(lambda: pytest.fail("No funds"), 32000)
    assert after.status()["cost"] == 5_655_000
    assert after.status()["calls"] == 2
    after.closed.set()
    with pytest.raises(RuntimeError, match="closed"):
        after.invoke(lambda: pytest.fail("Revoked"), 32000)


def test_isolated_pilot_journey(tmp_path):
    from test_workspace import Engine
    host = "disposable.app.lhr.life"
    origin = "https://" + host
    pilot = Pilot(tmp_path, host, scanner=lambda _: None, vault=vault(tmp_path))
    app = create_app(pilot=pilot, engine=Engine())
    with TestClient(app, base_url=origin, headers={"origin":origin,"x-workspace":"1"}) as client:
        assert client.get("/api/setup",headers={"x-forwarded-proto":"http"}).status_code == 403
        assert pilot.approve(request_login(client, pilot))
        assert client.post("/api/cases",json={"title":"test"},headers={"origin":"http://"+host}).status_code == 403
        url = "/api/cases/" + client.post("/api/cases",json={"title":"Sample"}).json()
        assert client.post(url+"/documents", files={"file":("notice.txt",b"Example")}).is_success
        pool = app.state.workspace.pool
        for status in ("waiting","done","done"):
            assert client.post(url+"/messages",json={"text":"Test"}).status_code == 202
            pool.submit(lambda: None).result(timeout=10)
            progress = client.get(url+"/progress").json()
            assert set(progress)=={"status","stage"} and progress["status"]==status
        result = client.get(url).json()
        assert result["messages"][-1][1]=="Follow-up received"
        report = result["reports"][0]
        assert "text" not in report["sources"]["A"]
        path = url+"/reports/"+report["id"]
        assert client.get(path+"/source?key=A").json()["passage"]=="Excerpt"
        assert client.post(path+"/feedback",json={"text":"Check source","kind":"citation_error","target":"A"}).is_success
        assert (pilot.root/"workspace"/result["id"]/"feedback.jsonl").is_file()
        assert client.get("/api/usage").json()["today"]["followups"]==2
        pilot.revoke()
        assert client.get(url+"/progress").status_code == 403


def test_client_material_is_encrypted_at_rest(tmp_path):
    """Nothing the reviewer sends is readable in any file the trial leaves on disk."""
    from test_workspace import Engine
    secret = "Qadir-Khan-7731"
    pilot = Pilot(tmp_path, HOST, scanner=lambda _: None, vault=vault(tmp_path))
    app = create_app(pilot=pilot, engine=Engine())
    with TestClient(app, base_url=URL, headers={"x-forwarded-proto": "https", "origin": URL,
                                                "x-workspace": "1"}) as c:
        assert pilot.approve(request_login(c, pilot))
        url = "/api/cases/" + c.post("/api/cases", json={"title": secret + " v. Bank"}).json()
        name = secret + " notice.txt"
        assert c.post(url + "/documents", files={"file": (name, b"Example")}).is_success
        case = c.get(url).json()
        assert case["title"].startswith(secret) and case["documents"][0]["name"] == name
        assert c.get(url + "/documents/" + case["documents"][0]["id"]).content == b"Example"
        assert c.get("/api/cases").json()["cases"][0]["title"].startswith(secret)
        pool = app.state.workspace.pool
        for status in ("waiting", "done"):
            assert c.post(url + "/messages", json={"text": "Facts about " + secret}).status_code == 202
            pool.submit(lambda: None).result(timeout=10)
            assert c.get(url + "/progress").json()["status"] == status
        report = c.get(url).json()["reports"][0]
        path = url + "/reports/" + report["id"]
        assert c.put(path, json={"text": "Edited " + secret}).is_success
        assert c.post(path + "/feedback", json={"text": "Wrong for " + secret, "kind": "citation_error",
                                                "target": "A"}).is_success
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) >= 4
    for path in files:
        assert secret.encode() not in path.read_bytes(), path
        assert b"Example" not in path.read_bytes(), path
        assert secret not in str(path)
    # A restart with the same key reads everything back.
    again = Pilot(tmp_path, HOST, scanner=lambda _: None, vault=vault(tmp_path))
    assert create_app(pilot=again).state.workspace.summaries("lawyer")[0][1].startswith(secret)


def test_new_key_never_replaces_a_lost_one(tmp_path):
    vault(tmp_path)
    (tmp_path / "runs.sqlite").write_bytes(b"")
    (tmp_path / "key.dpapi").unlink()
    with pytest.raises(RuntimeError, match="without its key"):
        vault(tmp_path)


def test_checkpoints_are_encrypted(tmp_path):
    from typing import TypedDict
    from langgraph.graph import END, START, StateGraph
    from legal_ai.system import saver

    class State(TypedDict):
        facts: str

    graph = StateGraph(State)
    graph.add_node("read", lambda state: {"facts": state["facts"] + " read"})
    graph.add_edge(START, "read")
    graph.add_edge("read", END)
    store = saver(tmp_path / "runs.sqlite", serde=vault(tmp_path).serde())
    app = graph.compile(checkpointer=store)
    config = {"configurable": {"thread_id": "t"}}
    assert app.invoke({"facts": "Qadir-Khan-7731"}, config)["facts"].endswith("read")
    store.conn.commit()
    assert b"Qadir" not in (tmp_path / "runs.sqlite").read_bytes()
    assert app.get_state(config).values["facts"] == "Qadir-Khan-7731 read"


def test_intake_reads_encrypted_documents_in_memory(tmp_path):
    from pathlib import Path
    from legal_ai.intake import read_inputs
    stored = {"notice.txt": "Notice served on 3 May.".encode()}
    (page,) = read_inputs([tmp_path / "notice.txt"], open_file=lambda p: stored[Path(p).name])
    assert page.source == "notice.txt" and page.text == "Notice served on 3 May."


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows DPAPI")
def test_windows_key_protection(tmp_path):
    from legal_ai.pilot_vault import protect, unprotect
    key = b"k" * 32
    wrapped = protect(key)
    assert key not in wrapped and unprotect(wrapped) == key
    first = Vault(tmp_path)
    assert Vault(tmp_path).open(first.seal(b"x", b"case"), b"case") == b"x"


def test_link_shown_only_when_live_and_locked():
    import httpx
    from legal_ai.pilot_host import link_state
    proof = "instance-proof"
    ours = {"x-daftar-instance": proof, "server": "cloudflare"}
    served = httpx.Response(200, text='"' + proof + '"', headers=ours)
    access = httpx.Response(302, headers={"location": "https://team.cloudflareaccess.com/cdn-cgi/access/login/x",
                                          "server": "cloudflare"})
    refused = httpx.Response(403, headers={"server": "cloudflare"})
    tunnel_down = httpx.Response(530, headers={"server": "cloudflare"})
    # No answer yet (DNS not published, connection failed) or a Cloudflare error page: keep waiting.
    for locked in (False, True):
        assert link_state(None, proof, locked) == "wait"
        assert link_state(tunnel_down, proof, locked) == "wait"
    # Without the lock, only this instance's own proof counts.
    assert link_state(served, proof, False) == "ready"
    assert link_state(access, proof, False) == "wait"
    assert link_state(httpx.Response(200, text='"' + proof + '"'), proof, False) == "wait"
    # With the lock, Cloudflare Access must answer, and this instance must never answer directly.
    assert link_state(access, proof, True) == "ready"
    assert link_state(refused, proof, True) == "wait"
    quick = "https://login.trycloudflare.com/authorize?state=example"
    assert link_state(httpx.Response(302, headers={"location": quick}), proof, True) == "ready"
    for bad in (quick.replace("https:", "http:"), quick.replace(".com/", ".com.example/"),
                "https://example.org/?redirect=" + quick, "https://login.trycloudflare.com/other"):
        assert link_state(httpx.Response(302, headers={"location": bad}), proof, True) == "wait"
    for leak in (served, httpx.Response(403, headers=ours), httpx.Response(302, headers={**ours, "location": "/"})):
        with pytest.raises(RuntimeError, match="without the email lock"):
            link_state(leak, proof, True)


def test_every_trial_response_is_stamped(trial):
    c, gate = trial
    for response in (c.get("/api/reachable"), c.get("/api/cases"), c.get("/api/setup", headers={"Host": "localhost"})):
        assert response.headers["x-daftar-instance"] == gate.proof
