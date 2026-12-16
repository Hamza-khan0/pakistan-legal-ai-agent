"""Private trial controls. No public link, scanner subprocess or hosted calls."""
import io
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from legal_ai.app import create_app
from legal_ai.pilot import Meter, Pilot
from legal_ai.pilot_upload import validate

HOST = "trial.trycloudflare.com"
URL = "https://" + HOST


@pytest.fixture
def trial(tmp_path):
    gate = Pilot(tmp_path, HOST, scanner=lambda _: None)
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
    assert len(list((gate.root / "workspace" / cid).rglob("exam.txt"))) == 1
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
    pilot = Pilot(tmp_path, host, scanner=lambda _: None)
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
