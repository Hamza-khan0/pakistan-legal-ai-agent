"""Local integration fixture. No real case, model, credentials or network calls."""
from fastapi.testclient import TestClient

from legal_ai.app import create_app


class Engine:
    status = "new"
    open_file = None        # set by the trial workspace to read its encrypted documents
    feedback_seal = None

    def snapshot(self, thread):
        return {"status": self.status}

    def start(self, **options):
        read = self.open_file or (lambda path: path.read_bytes())
        assert read(options["files"][0]) == b"Example"
        yield dict(type="stage_started", label="Reading case")
        self.status = "waiting"
        yield dict(type="question", questions=["When was the notice served?"])
        yield dict(type="run_finished", status="waiting")

    def answer(self, thread, text):
        self.status = "done"
        result = dict(id="example", created="today", document="memo", notices=[], client_questions=[],
                      memo=dict(title="Research note", status="qualified", question_presented=text, sections=[], withheld=[]),
                      components=dict(gate="advisory"), llm=dict(models={"test":"fixture"}),
                      record=dict(summary="Example", facts=[], timeline=[], jurisdiction="Sindh", objective="", procedural_stage=""),
                      verification=dict(conflicts=[], attempts=[dict(passed=0, qualified=0, failed=0)]),
                      evidence=dict(issues=[], authorities={"A":dict(citation="Example authority", text="Excerpt")}))
        yield dict(type="report", result=result)
        yield dict(type="run_finished", status="done")

    def message(self, thread, text):
        yield dict(type="reply", text="Follow-up received")
        yield dict(type="run_finished", status="done")


def test_workspace(tmp_path):
    app = create_app(tmp_path, Engine())
    ws = app.state.workspace
    with TestClient(app) as client:
        auth = dict(name="lawyer", password="synthetic passphrase", create=True)
        assert client.get("/api/cases").status_code == 401
        assert client.post("/api/login",json=auth).status_code == 403
        client.headers["x-workspace"]="1"
        assert client.post("/api/login",json=auth).is_success
        assert client.post("/api/login",json=auth).status_code == 403
        url="/api/cases/"+client.post("/api/cases",json={"title":"Case A"}).json()
        files=url+"/documents"
        assert client.post(files,files={"file":("bad.exe",b"bad")}).status_code==400
        assert client.post(files,files={"file":("notice.txt",b"Example")}).is_success
        doc=files+"/"+client.get(url).json()["documents"][0]["id"]
        assert client.get(doc).content==b"Example"
        for status in ("waiting","done","done"):
            assert client.post(url+"/messages",json={"text":"Research notice"}).status_code==202
            ws.pool.submit(lambda:None).result(timeout=10)
            case=client.get(url).json()
            assert case["status"]==status, case["stage"]
        assert client.delete(doc).status_code==409
        assert case["messages"][-1][1]=="Follow-up received"
        report=url+"/reports/"+case["reports"][0]["id"]
        assert client.put(report,json={"text":"Edited"}).is_success
        assert client.post(report+"/feedback",json={"kind":"citation_error","text":"Check","target":"A"}).is_success
        saved=client.get(url).json()["reports"][0]
        assert saved["edit"]=="Edited" and "Research note" in saved["original"]
        assert saved["feedback"][0]["reviewer"]=="lawyer"
        token=client.cookies["session"]
        client.post("/api/logout")
        assert client.get(url,headers={"cookie":"session="+token}).status_code==401
        client.cookies.set("session",ws.login("another","different password",create=True))
        assert client.get("/api/cases").json()["cases"]==[]
        for endpoint in (url,doc,report+"/source?key=A"):
            assert client.get(endpoint).status_code==404
        assert client.put(report,json={"text":"overwrite"}).status_code==404
        assert client.post(url+"/messages",json={"text":"read"}).status_code==404


if __name__ == "__main__":
    import os
    import tempfile
    from pathlib import Path
    import uvicorn
    with tempfile.TemporaryDirectory() as folder:
        uvicorn.run(create_app(Path(folder), Engine()), host="127.0.0.1", port=int(os.getenv("DAFTAR_TEST_PORT", "8766")))
