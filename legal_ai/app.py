"""Same-origin API and compiled React assets for a local legal workspace."""
import json
import re
import time
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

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


def create_app(root=config.DATA / "Case Runs" / "workspace", engine=None):
    app = FastAPI(docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    ws = Workspace(root, engine)
    app.state.workspace = ws

    @app.middleware("http")
    async def protect(request: Request, next_handler):
        if request.method != "GET" and request.headers.get("x-workspace") != "1":
            return Response(status_code=403)
        response = await next_handler(request)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"})
        return response

    def owner(request: Request):
        with ws.db() as db:
            row = db.execute("SELECT owner FROM sessions WHERE id=? AND expires>?",
                             (digest(request.cookies.get("session", "")), time.time())).fetchone()
        if not row:
            raise HTTPException(401, "Sign in required")
        return row[0]

    @app.get("/api/setup")
    def setup():
        with ws.db() as db:
            return not db.execute("SELECT 1 FROM users").fetchone()

    @app.post("/api/login")
    def login(body: Credentials, response: Response):
        token = ws.login(body.name, body.password, body.create, bootstrap=True)
        response.set_cookie("session", token, httponly=True, samesite="strict", max_age=28800)
        return body.name

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        with ws.db() as db:
            db.execute("DELETE FROM sessions WHERE id=?", (digest(request.cookies.get("session", "")),))
        response.delete_cookie("session")

    @app.get("/api/cases")
    def cases(user=Depends(owner)):
        with ws.db() as db:
            rows = db.execute("""SELECT id,json_extract(data,'$.title'),json_extract(data,'$.status'),
                             json_extract(data,'$.archived') FROM cases WHERE owner=? ORDER BY modified DESC""", (user,))
            return dict(user=user, kinds=review.KINDS, cases=[dict(id=i,title=t,status=s,archived=bool(a)) for i,t,s,a in rows])

    @app.post("/api/cases")
    def create(body: Matter, user=Depends(owner)):
        cid = uuid4().hex
        data = dict(**body.model_dump(), id=cid, thread=uuid4().hex, messages=[], documents=[],
                    reports=[], status="new", stage="")
        with ws.db() as db:
            db.execute("INSERT INTO cases VALUES(?,?,?,?)", (cid,user,time.time(),json.dumps(data)))
        return cid

    @app.get("/api/cases/{cid}")
    def case(cid: str, user=Depends(owner)):
        with ws.case(user, cid) as data:
            data.pop("thread")
            data.pop("pending", None)
            for report in data["reports"]:
                result = report.pop("result")
                report["sources"] = result["evidence"]["authorities"]
                report["status"] = result["memo"]["status"]
            return data

    @app.put("/api/cases/{cid}")
    def update(cid: str, body: Matter, user=Depends(owner)):
        with ws.case(user, cid, True) as data:
            if data["status"] != "new" and data["region"] != body.region:
                raise HTTPException(409, "Jurisdiction is fixed after intake")
            data.update(body.model_dump())

    @app.post("/api/cases/{cid}/documents")
    def upload(cid: str, file: UploadFile, user=Depends(owner)):
        name = re.sub(r"[^a-zA-Z0-9 ._-]", "_", file.filename or "").strip(". ")
        if len(name)>120 or Path(name).is_reserved() or Path(name).suffix.lower() not in {".pdf",".docx",".txt",".md",".png",".jpg",".jpeg"}:
            raise HTTPException(400, "Use PDF, DOCX, TXT, MD, PNG or JPEG")
        if not file.size or file.size > 20*1024**2:
            raise HTTPException(413, "Choose a nonempty file up to 20 MB")
        with ws.case(user, cid, True) as data:
            if data["status"] != "new" or any(d["name"] == name for d in data["documents"]):
                raise HTTPException(409, "Intake closed or filename already used")
            did = uuid4().hex
            folder = root / cid / did
            folder.mkdir(parents=True)
            (folder / name).write_bytes(file.file.read())
            data["documents"].append(dict(id=did,name=name,size=file.size))

    @app.api_route("/api/cases/{cid}/documents/{did}", methods=["GET","DELETE"])
    def document(request: Request, cid: str, did: str, user=Depends(owner)):
        remove = request.method == "DELETE"
        with ws.case(user, cid, remove) as data:
            for doc in data["documents"]:
                if doc["id"] == did:
                    path = root / cid / did / doc["name"]
                    if not remove:
                        return FileResponse(path, filename=doc["name"], media_type="application/octet-stream")
                    if data["status"] != "new":
                        raise HTTPException(409, "Intake closed")
                    data["documents"].remove(doc)
                    path.unlink()
                    return
            raise HTTPException(404)

    @app.post("/api/cases/{cid}/messages", status_code=202)
    def send(cid: str, body: Text, user=Depends(owner)):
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
        with ws.case(user,cid,True) as data:
            report = find(data,rid)
            try:
                entry = review.record_feedback(report["result"],body.kind,body.text,body.target,user,
                                               root / cid / "feedback.jsonl")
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
