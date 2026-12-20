"""Single-worker local workspace. SQLite transactions never span inference."""
import hashlib
import json
import secrets
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from . import review


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=2, maxmem=67108864)


class Workspace:
    def __init__(self, root, engine=None, *, pilot=None):
        self.pilot = pilot
        # The trial encrypts every saved case and document. The regular workspace does not.
        self.vault = pilot.vault if pilot else None
        self._job_lock = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)
        self.root, self.engine = root, engine
        self.pool = ThreadPoolExecutor(max_workers=1)
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY,salt BLOB,hash BLOB);
                CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,owner TEXT,expires REAL);
                CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY,owner TEXT,modified REAL,data TEXT);
                CREATE INDEX IF NOT EXISTS owned ON cases(owner, modified);
            """)
            if not self.vault:
                db.execute("""UPDATE cases SET data=json_set(data,'$.status','failed','$.stage','Interrupted. Retry to resume.')
                              WHERE json_extract(data,'$.status')='running'""")
            else:
                for cid, raw in db.execute("SELECT id,data FROM cases").fetchall():
                    data = self.load(raw)
                    if data["status"] == "running":
                        data.update(status="failed", stage="Interrupted. Retry to resume.")
                        db.execute("UPDATE cases SET data=? WHERE id=?", (self.dump(data), cid))

    def load(self, raw):
        return json.loads(self.vault.open_text(raw, b"case") if self.vault else raw)

    def dump(self, data):
        text = json.dumps(data)
        return self.vault.seal_text(text, b"case") if self.vault else text

    def summaries(self, owner):
        """(id, title, status, archived) for each of the owner's cases, newest first."""
        with self.db() as db:
            if not self.vault:
                return db.execute("""SELECT id,json_extract(data,'$.title'),json_extract(data,'$.status'),
                                     json_extract(data,'$.archived') FROM cases WHERE owner=? ORDER BY modified DESC""",
                                  (owner,)).fetchall()
            rows = db.execute("SELECT id,data FROM cases WHERE owner=? ORDER BY modified DESC", (owner,)).fetchall()
        return [(cid, d["title"], d["status"], d.get("archived")) for cid, d in ((cid, self.load(raw)) for cid, raw in rows)]

    def document_path(self, cid, doc):
        # Encrypted documents are stored under a neutral name, so file names stay private too.
        return self.root / cid / doc["id"] / ("sealed" if self.vault else doc["name"])

    def write_document(self, cid, doc, payload):
        path = self.document_path(cid, doc)
        path.parent.mkdir(parents=True)
        if self.vault:
            path.write_bytes(self.vault.seal(payload, b"document"))
        elif isinstance(payload, bytes):
            path.write_bytes(payload)
        else:
            with path.open("xb") as target:
                shutil.copyfileobj(payload, target, length=1024**2)

    def read_document(self, path):
        """The document at a path handed to the research engine. Encrypted copies are opened in memory."""
        path = Path(path)
        if not self.vault:
            return path.read_bytes()
        return self.vault.open((path.parent / "sealed").read_bytes(), b"document")

    def seal_line(self, line):
        return self.vault.seal_text(line, b"feedback")

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / "app.sqlite", timeout=15)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def login(self, name, password, create=False, bootstrap=False):
        if create:
            salt = secrets.token_bytes(16)
            hashed = password_hash(password, salt)
            with self.db() as db:
                if bootstrap and db.execute("SELECT 1 FROM users").fetchone():
                    raise HTTPException(403, "Ask the workspace administrator for an account.")
                if not db.execute("INSERT OR IGNORE INTO users VALUES(?,?,?)", (name, salt, hashed)).rowcount:
                    raise HTTPException(409, "Name in use")
        with self.db() as db:
            row = db.execute("SELECT salt,hash FROM users WHERE name=?", (name,)).fetchone()
        if not secrets.compare_digest(password_hash(password, row[0] if row else bytes(16)), row[1] if row else b""):
            raise HTTPException(401, "Invalid credentials")
        token = secrets.token_urlsafe(32)
        with self.db() as db:
            db.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), name, time.time()+28800))
        return token

    @contextmanager
    def case(self, owner, cid, write=False):
        with self.db() as db:
            row = db.execute("SELECT data FROM cases WHERE owner=? AND id=?", (owner, cid)).fetchone()
            if not row:
                raise HTTPException(404, "Case unavailable")
            data = self.load(row[0])
            yield data
            if write:
                db.execute("UPDATE cases SET data=?,modified=? WHERE id=?", (self.dump(data), time.time(), cid))

    def queue(self, owner, cid, message):
        if self.pilot and not self._job_lock.acquire(blocking=False):
            raise HTTPException(409, "One research job is already running.")
        try:
            self._queue(owner, cid, message)
        except Exception:
            if self.pilot:
                self._job_lock.release()
            raise

    def _queue(self, owner, cid, message):
        with self.case(owner, cid, True) as case:
            status = case["status"]
            if status == "running":
                raise HTTPException(409, "Research in progress")
            if self.pilot:
                self.pilot.meter.take("research" if status in ("new", "failed") else "followups")
            if status != "failed":
                case["messages"].append(["You", message])
                case["pending"] = message
            case.update(status="running", stage="Queued")
        future = self.pool.submit(self.run, owner, cid, case)
        if self.pilot:
            future.add_done_callback(lambda _: self._job_lock.release())

    def run(self, owner, cid, case):
        thread = case["thread"]
        try:
            with self.case(owner, cid, True) as current:
                current["stage"] = "Opening research pipeline"
            if self.engine is None:
                from .system import LegalSystem
                self.engine = self.pilot.load() if self.pilot else LegalSystem.load()
            if self.vault:
                self.engine.open_file = self.read_document
                self.engine.feedback_seal = self.seal_line
            snap = self.engine.snapshot(thread)
            message = case["pending"]
            if snap["status"] == "new":
                files = [self.root / cid / d["id"] / d["name"] for d in case["documents"]]
                stream = self.engine.start(files=files, text=message, jurisdiction=case["region"],
                                           ask=True, thread_id=thread)
            elif snap["status"] == "waiting":
                stream = self.engine.answer(thread, message)
            elif snap["status"] == "stopped":
                stream = self.engine.retry(thread)
            else:
                stream = self.engine.message(thread, message)
            for event in stream:
                kind = event["type"]
                with self.case(owner, cid, True) as current:
                    if kind == "stage_started":
                        current["stage"] = event["label"]
                    elif kind in ("question", "reply"):
                        body = event["text"] if kind == "reply" else "\n".join(event["questions"])
                        current["messages"].append(["Research", body])
                    elif kind == "report":
                        result = event["result"]
                        current["reports"].append(dict(id=uuid4().hex, result=result,
                                                       original=review.markdown(result), edit=None, feedback=[]))
                        current["messages"].append(["Research", result["memo"]["title"] + " · Report ready"])
                    elif kind == "run_finished":
                        current.update(status=event["status"], stage=event["status"])
                    elif kind == "failed":
                        raise RuntimeError(event.get("stage"))
        except Exception as exc:
            with self.case(owner, cid, True) as current:
                current.update(status="failed", stage=f"{current['stage']} failed ({type(exc).__name__}). Check configuration and inputs.")
                if self.pilot and self.pilot.meter.blocked:
                    current["stage"] = "Daily budget cannot cover the next call. Retry after midnight Pakistan time."
