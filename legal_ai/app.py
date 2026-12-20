"""Same-origin API and compiled React assets for a local legal workspace."""
import re
import time
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.middleware.gzip import GZipMiddleware

from . import config, review
from .workspace import Workspace, digest


class Credentials(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_.-]{2,48}$")
    password: str = Field(min_length=12, max_length=256)
    create: bool = False


class Matter(BaseModel):
    title: str = Field(max_length=150, pattern=r"\S")
    region: str = Field(default="Sindh", max_length=80)
    archived: bool = False


class Text(BaseModel):
    text: str = Field(max_length=2000000, pattern=r"\S")


class Feedback(Text):
    kind: str
    target: str | None = None


def create_app(root=config.DATA / "Case Runs" / "workspace", engine=None, *, pilot=None):
    app = FastAPI(docs_url=None, redoc_url=None)
    hosts = [pilot.host] if pilot else ["localhost", "127.0.0.1", "testserver"]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts, www_redirect=False)
    if pilot:
        root = pilot.root / "workspace"
        app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=4)
    ws = Workspace(root, engine, pilot=pilot)
    app.state.workspace = ws

    @app.middleware("http")
    async def protect(request: Request, next_handler):
        if request.method != "GET" and request.headers.get("x-workspace") != "1":
            return Response(status_code=403)
        response = await pilot.guard(request) if pilot else None
        if response is None:
            response = await next_handler(request)
        if pilot:
            response.headers.update({"Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
                                     "Strict-Transport-Security": "max-age=86400",
                                     "Permissions-Policy": "microphone=(), camera=(), geolocation=()",
                                     # Lets the host tell this instance's answers from the email lock's.
                                     "X-Daftar-Instance": pilot.proof})
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"})
        if pilot and request.url.path.startswith("/assets/") and response.status_code == 200:
            response.headers["Cache-Control"] = "private, max-age=3600, immutable"
        return response

    def owner(request: Request):
        if pilot:
            return pilot.owner(request)
        with ws.db() as db:
            row = db.execute("SELECT owner FROM sessions WHERE id=? AND expires>?",
                             (digest(request.cookies.get("session", "")), time.time())).fetchone()
        if not row:
            raise HTTPException(401, "Sign in required")
        return row[0]

    @app.get("/api/setup")
    def setup(request: Request):
        if pilot:
            with pilot.lock:
                if pilot.matches(request) and pilot.state() == "pending":
                    return {"pending": pilot.code}
            return False
        with ws.db() as db:
            return not db.execute("SELECT 1 FROM users").fetchone()

    @app.post("/api/login")
    def login(body: Credentials, response: Response):
        if pilot:
            return pilot.login(body, response)
        token = ws.login(body.name, body.password, body.create, bootstrap=True)
        response.set_cookie("session", token, httponly=True, samesite="strict", max_age=28800)
        return body.name

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        if pilot:
            return pilot.logout(request, response)
        with ws.db() as db:
            db.execute("DELETE FROM sessions WHERE id=?", (digest(request.cookies.get("session", "")),))
        response.delete_cookie("session")

    if pilot:
        @app.get("/api/reachable")
        def reachable():
            return pilot.proof

        @app.get("/api/access")
        def access(request: Request):
            with pilot.lock:
                if not pilot.matches(request):
                    return {"state": "expired"}
                return {"state": pilot.state(), "code": pilot.code}

        @app.get("/api/usage")
        def usage(user=Depends(owner)):
            from .pilot import LIMITS
            return dict(today=pilot.meter.status(), limits=LIMITS, budget=pilot.meter.limit,
                        blocked=pilot.meter.blocked)

        @app.get("/api/cases/{cid}/progress")
        def progress(cid: str, user=Depends(owner)):
            # Keep the full reports and source text off the polling response.
            with ws.case(user, cid) as data:
                return {"status": data["status"], "stage": data["stage"]}

    @app.get("/api/cases")
    def cases(user=Depends(owner)):
        rows = ws.summaries(user)
        return dict(user=user, pilot=bool(pilot), kinds=review.KINDS, cases=[dict(id=i,title=t,status=s,archived=bool(a)) for i,t,s,a in rows])

    @app.post("/api/cases")
    def create(body: Matter, user=Depends(owner)):
        if pilot:
            pilot.meter.take("cases")
        cid = uuid4().hex
        data = dict(**body.model_dump(), id=cid, thread=uuid4().hex, messages=[], documents=[],
                    reports=[], status="new", stage="")
        with ws.db() as db:
            db.execute("INSERT INTO cases VALUES(?,?,?,?)", (cid,user,time.time(),ws.dump(data)))
        return cid

    @app.get("/api/cases/{cid}")
    def case(cid: str, user=Depends(owner)):
        with ws.case(user, cid) as data:
            data.pop("thread")
            data.pop("pending", None)
            for report in data["reports"]:
                result = report.pop("result")
                report["sources"] = result["evidence"]["authorities"]
                if pilot:
                    # The viewer already retrieves the chosen passage on demand.
                    report["sources"] = {key: {"citation": source["citation"],
                                               "excluded_only": source.get("excluded_only", False)}
                                         for key, source in report["sources"].items()}
                report["status"] = result["memo"]["status"]
            return data

    @app.put("/api/cases/{cid}")
    def update(cid: str, body: Matter, user=Depends(owner)):
        with ws.case(user, cid, True) as data:
            if data["status"] != "new" and data["region"] != body.region:
                raise HTTPException(409, "Jurisdiction is fixed after intake")
            data.update(body.model_dump())

    @app.post("/api/cases/{cid}/documents")
    def upload(cid: str, request: Request, file: UploadFile, user=Depends(owner)):
        name = re.sub(r"[^a-zA-Z0-9 ._-]", "_", file.filename or "").strip(". ")
        if len(name)>120 or Path(name).is_reserved() or Path(name).suffix.lower() not in {".pdf",".docx",".txt",".md",".png",".jpg",".jpeg"}:
            raise HTTPException(400, "Use PDF, DOCX, TXT, MD, PNG or JPEG")
        if not file.size or file.size > config.MAX_DOCUMENT_BYTES:
            raise HTTPException(413, "Choose a nonempty file up to 500 MB")
        payload = file.file
        def check_capacity(data):
            if len(data["documents"]) >= 10 or sum(d["size"] for d in data["documents"]) + file.size > config.MAX_DOCUMENT_BYTES:
                raise HTTPException(413, "Limit of ten files and 500 MB per case.")
        if pilot:
            from .pilot_upload import inspect_upload
            with ws.case(user, cid) as data:
                if data["status"] != "new":
                    raise HTTPException(409, "Intake closed")
                check_capacity(data)
            pilot.meter.take("uploads")
            payload = file.file.read()
            inspect_upload(pilot, name, payload)
            pilot.owner(request)
        with ws.case(user, cid, True) as data:
            if pilot:
                check_capacity(data)
            if data["status"] != "new" or any(d["name"].casefold() == name.casefold() for d in data["documents"]):
                raise HTTPException(409, "Intake closed or filename already used")
            doc = dict(id=uuid4().hex,name=name,size=file.size)
            ws.write_document(cid, doc, payload)
            data["documents"].append(doc)

    @app.api_route("/api/cases/{cid}/documents/{did}", methods=["GET","DELETE"])
    def document(request: Request, cid: str, did: str, user=Depends(owner)):
        remove = request.method == "DELETE"
        with ws.case(user, cid, remove) as data:
            for doc in data["documents"]:
                if doc["id"] == did:
                    path = ws.document_path(cid, doc)
                    if not remove:
                        if ws.vault:
                            return Response(ws.read_document(path), media_type="application/octet-stream",
                                            headers={"Content-Disposition": f'attachment; filename="{doc["name"]}"'})
                        return FileResponse(path, filename=doc["name"], media_type="application/octet-stream")
                    if data["status"] != "new":
                        raise HTTPException(409, "Intake closed")
                    data["documents"].remove(doc)
                    path.unlink()
                    return
            raise HTTPException(404)

    @app.post("/api/cases/{cid}/messages", status_code=202)
    def send(cid: str, body: Text, user=Depends(owner)):
        if pilot and (not body.text.strip() or len(body.text)>32000):
            raise HTTPException(400, "Enter up to 32,000 characters.")
        ws.queue(user,cid,body.text)

    def find(data, rid):
        for report in data["reports"]:
            if report["id"] == rid:
                return report
        raise HTTPException(404)

    @app.put("/api/cases/{cid}/reports/{rid}")
    def edit(cid: str, rid: str, body: Text, user=Depends(owner)):
        with ws.case(user,cid,True) as data:
            find(data,rid)["edit"] = body.text

    @app.post("/api/cases/{cid}/reports/{rid}/feedback")
    def feedback(cid: str, rid: str, body: Feedback, user=Depends(owner)):
        if pilot and (len(body.text)>4000 or len(body.target or "")>180):
            raise HTTPException(400, "Shorten the feedback or paragraph reference.")
        with ws.case(user,cid,True) as data:
            report = find(data,rid)
            try:
                entry = review.record_feedback(report["result"],body.kind,body.text,body.target,user,
                                               root / cid / "feedback.jsonl",
                                               seal=ws.seal_line if ws.vault else None)
            except ValueError as exc:
                raise HTTPException(400,str(exc)) from None
            report["feedback"].append(entry)

    @app.get("/api/cases/{cid}/reports/{rid}/source")
    def source(cid: str, rid: str, key: str, user=Depends(owner)):
        with ws.case(user,cid) as data:
            result = find(data,rid)["result"]
            for issue in result["evidence"]["issues"]:
                for group in issue.get("assessment",{}).get("package",{}).values():
                    for item in group:
                        if item["authority_id"] == key:
                            return item
            saved = result["evidence"]["authorities"].get(key)
            if saved:
                return dict(**saved, passage=saved["text"], stance="unassessed")
            raise HTTPException(404)

    app.mount("/", StaticFiles(directory=config.REPO / "web/dist", html=True, check_dir=False))
    return app


if __name__ == "__main__":
    import argparse
    import getpass
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-user", help="Provision an account while the server is stopped")
    args = parser.parse_args()
    if args.add_user:
        password = getpass.getpass("Password (12 or more characters): ")
        if password != getpass.getpass("Confirm password: "):
            parser.error("Passwords differ")
        if not 12 <= len(password) <= 256 or not re.fullmatch(r"[a-zA-Z0-9_.-]{2,48}", args.add_user):
            parser.error("Invalid account name or password length")
        workspace = create_app().state.workspace
        workspace.login(args.add_user, password, create=True)
    else:
        uvicorn.run(create_app(), host="127.0.0.1", port=8765)
