"""One invited reviewer. Approval and credentials live only in the host process."""
import re
import secrets
import sqlite3
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from . import config

COOKIE = "__Host-daftar"
PKT = timezone(timedelta(hours=5))
LIMITS = {"cases": 3, "research": 5, "followups": 15, "uploads": 30}
SESSION_SECONDS = 2 * 3600
MODEL = "anthropic:claude-opus-5-5"


def day():
    return datetime.now(PKT).date().isoformat()


class Meter:
    """One pilot process. Atomic PKT-day reservations in micro USD survive restarts."""

    def __init__(self, path, limit=10_000_000):
        self.path, self.limit = path, limit
        self.serial = threading.Lock()
        self.closed = threading.Event()
        self.blocked = False
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS daily(
                day TEXT PRIMARY KEY, cases INTEGER DEFAULT 0, research INTEGER DEFAULT 0,
                followups INTEGER DEFAULT 0, uploads INTEGER DEFAULT 0,
                calls INTEGER DEFAULT 0, cost INTEGER DEFAULT 0)""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        try:
            db.row_factory = sqlite3.Row
            with db:
                yield db
        finally:
            db.close()

    def status(self):
        with self.connect() as db:
            row = db.execute("SELECT * FROM daily WHERE day=?", (day(),)).fetchone()
            return dict(row) if row else dict.fromkeys([*LIMITS, "calls", "cost"], 0)

    def take(self, field):
        if field not in LIMITS:
            raise ValueError("Unknown counter")
        today = day()
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO daily(day) VALUES(?)", (today,))
            if not db.execute(f"UPDATE daily SET {field}={field}+1 WHERE day=? AND {field}<?",
                              (today, LIMITS[field])).rowcount:
                raise HTTPException(429, f"Daily {field} limit reached. Resets at midnight Pakistan time.")

    def invoke(self, operation, max_tokens):
        # Serialize only the hosted calls. Reserve a full 1M input context at the
        # higher 5-minute cache-write price, plus all allowed output. Never refund
        # uncertain calls. This estimate depends on the pinned standard tariff.
        with self.serial:
            today = day()
            reserve = 5_000_000 + 20 * max_tokens
            if self.closed.is_set():
                raise RuntimeError("Pilot closed")
            with self.connect() as db:
                db.execute("INSERT OR IGNORE INTO daily(day) VALUES(?)", (today,))
                ok = db.execute("""UPDATE daily SET calls=calls+1,cost=cost+?
                    WHERE day=? AND cost+?<=?""", (reserve, today, reserve, self.limit))
                self.blocked = not ok.rowcount
                if self.blocked:
                    raise RuntimeError("Insufficient pilot budget")
            reply = operation()
            used = getattr(reply["raw"], "usage_metadata", None) or {}
            counts = [used.get(key) for key in ("input_tokens", "output_tokens")]
            if all(type(n) is int and n > 0 for n in counts):
                actual = counts[0] * 5 + counts[1] * 20
                with self.connect() as db:
                    db.execute("UPDATE daily SET cost=cost+? WHERE day=?", (actual - reserve, today))
                if actual > reserve:
                    self.closed.set()
                    raise RuntimeError("Review pilot pricing")
            return reply


class Pilot:
    """One password per launch, one pending browser, one approved session."""

    def __init__(self, root, host, scanner=None, vault=None):
        from .pilot_vault import Vault
        self.root, self.host = root, host
        self.root.mkdir(parents=True, exist_ok=True)
        # Everything the reviewer saves is encrypted with this key.
        self.vault = vault or Vault(root)
        self.meter = Meter(root / "usage.sqlite")
        self.password = secrets.token_urlsafe(18)
        self.proof = secrets.token_urlsafe(24)
        self.lock = threading.RLock()
        self.attempts, self.traffic = deque(), deque()
        self.token = self.code = None
        self.expires = 0
        self.scanner = scanner

    def load(self):
        from .llm import Models
        from .system import LegalSystem, saver
        models = Models(meter=self.meter)
        if set(models.names.values()) != {MODEL} or not 0 < models.max_tokens <= 32000:
            raise ValueError("Pilot requires the reviewed model and output limit")
        return LegalSystem.load(models=models, checkpointer=saver(self.root / "runs.sqlite", serde=self.vault.serde()),
                                feedback_path=self.root / "feedback.jsonl")

    def state(self):
        with self.lock:
            if self.meter.closed.is_set():
                return "closed"
            if time.monotonic() >= self.expires:
                self.code = self.token = None
            return "pending" if self.code else "approved" if self.token else "signed out"

    def approve(self, code):
        with self.lock:
            if self.state() != "pending" or not secrets.compare_digest(self.code, code):
                return False
            self.code = None
            self.expires = time.monotonic() + SESSION_SECONDS
            return True

    def revoke(self):
        with self.lock:
            self.token = self.code = None
            self.password = secrets.token_urlsafe(18)
            self.meter.closed.set()

    def matches(self, request):
        with self.lock:
            return self.state() in ("approved", "pending") and secrets.compare_digest(
                self.token.encode(), request.cookies.get(COOKIE, "").encode())

    def owner(self, request):
        with self.lock:
            if not self.matches(request) or self.state() != "approved":
                raise HTTPException(401, "Sign in required")
            return "lawyer"

    def login(self, body, response):
        with self.lock:
            if body.create or body.name != "lawyer" or not secrets.compare_digest(
                    body.password.encode(), self.password.encode()):
                raise HTTPException(401, "Invalid credentials")
            if self.state() != "signed out":
                raise HTTPException(409, "A sign-in is already pending or active. Ask the host for help.")
            self.token = secrets.token_urlsafe(32)
            self.code = f"{secrets.randbelow(1_000_000):06d}"
            self.expires = time.monotonic() + 300
            response.set_cookie(COOKIE, self.token, secure=True, httponly=True, samesite="strict",
                                max_age=SESSION_SECONDS + 300)
            return {"code": self.code}

    def logout(self, request, response):
        with self.lock:
            if self.matches(request):
                self.token = self.code = None
            response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")

    def rate(self, login):
        now = time.monotonic()
        with self.lock:
            queue = self.attempts if login else self.traffic
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= (6 if login else 240):
                return False
            queue.append(now)
            return True

    async def guard(self, request):
        """Called before FastAPI parses any form, credentials or file."""
        def deny(code, detail="Request refused"):
            return JSONResponse({"detail": detail}, status_code=code)

        path, headers = request.url.path, request.headers
        if self.state() == "closed":
            return deny(403)
        # Some SSH relay nodes omit forwarded headers. Keep Secure host cookies
        # and exact HTTPS Origin on writes even there. Never trust an HTTP value.
        proto = headers.getlist("x-forwarded-proto")
        no_proto = not proto and self.host.endswith(".app.lhr.life")
        if headers.getlist("host") != [self.host] or (not no_proto and proto != ["https"]):
            return deny(403, "Use the private HTTPS link")
        if not self.rate(path == "/api/login"):
            return deny(429, "Please wait a minute before trying again.")
        write = request.method not in ("GET", "HEAD")
        if write and (headers.getlist("origin") != ["https://" + self.host]
                      or headers.get("x-workspace") != "1"):
            return deny(403)
        public = path in ("/", "/api/setup", "/api/login", "/api/access", "/api/logout",
                          "/api/reachable", "/favicon.ico")
        asset = re.fullmatch(r"/assets/[A-Za-z0-9_-]+\.(js|css)", path)
        if not public and not asset and (not self.matches(request) or self.state() != "approved"):
            return deny(401, "Sign in required")
        if write:
            upload = request.method == "POST" and re.fullmatch(r"/api/cases/[a-f0-9]{32}/documents", path)
            mime = headers.get("content-type", "").split(";")[0].lower()
            if upload and mime != "multipart/form-data":
                return deny(415)
            if not upload and mime not in ("application/json", ""):
                return deny(415)
            limit = config.MAX_DOCUMENT_BYTES + 16384 if upload else 8192 if public else 512 * 1024
            length = headers.get("content-length", "")
            if not length.isascii() or not length.isdecimal() or len(length) > 9 or int(length) > limit:
                return deny(413, "Request too large or missing size.")
            if headers.get("transfer-encoding") or headers.get("content-encoding"):
                return deny(400)
            # Let Starlette spool large uploads to disk. Uvicorn enforces the
            # declared length and the handler checks the parsed file size.
            if not upload and len(await request.body()) != int(length):
                return deny(400)
        return None
