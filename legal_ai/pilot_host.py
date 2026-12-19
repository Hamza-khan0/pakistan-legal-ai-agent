"""Windows-only pilot controller. No host operations are routed over HTTP."""
import hashlib
import os
from pathlib import Path
import queue
import re
import socket
import subprocess
import sqlite3
import threading
import time
from urllib.parse import urlsplit

import uvicorn

from .app import create_app
from .config import REPO
from .pilot import Pilot

VERSION = "2026.12.0"
SHA256 = "d0e5ea55d46d0d28e5b55029f5a960b08751594634eb75e43652aeeb0082bcba"
MAX_HOURS = 8
LINK_WAIT = 300     # seconds to wait for a new public link to become reachable
REDIRECTS = {301, 302, 303, 307, 308}


def link_state(response, proof, locked):
    """Whether the public link is live: "ready" or "wait".

    Every response from this instance carries X-Daftar-Instance. Without the email lock, the link is
    ready when it returns this instance's proof. With the lock, Cloudflare Access must answer first,
    by redirecting to its sign-in page. If this instance answers directly, the lock is
    missing and the link must not be shared."""
    if response is None:
        return "wait"
    ours = response.headers.get("x-daftar-instance") == proof
    if not locked:
        return "ready" if ours and response.status_code == 200 and response.text == '"' + proof + '"' else "wait"
    if ours:
        raise RuntimeError("Cloudflare served the trial without the email lock. This link was not shared.")
    where = response.headers.get("location", "")
    if response.status_code in REDIRECTS:
        try:
            target = urlsplit(where)
        except ValueError:
            return "wait"
        # Quick Tunnels use a separate sign-in service from named Access apps.
        if target.scheme == "https" and target.username is None:
            domain = target.netloc.lower()
            if domain == "login.trycloudflare.com" and target.path == "/authorize":
                return "ready"
            if domain.endswith(".cloudflareaccess.com") and target.path.startswith("/cdn-cgi/access/"):
                return "ready"
    # A generic denial can also be an edge outage. Don't share it as a login.
    return "wait"


class Tunnel:
    def __init__(self):
        self.server = self.process = self.pilot = None
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.closed = threading.Event()
        self.ready = threading.Event()
        self.waiting = ""       # progress shown in the host window while the link is checked

    def cloudflare(self):
        exe = Path(os.environ["LOCALAPPDATA"]) / "DaftarPilot" / "bin" / f"cloudflared-{VERSION}.exe"
        if not exe.is_file():
            raise RuntimeError("Install the verified tunnel binary first. See docs/pilot.md.")
        with exe.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise RuntimeError("Unexpected tunnel download. Check the approved version.")
        if (Path.home() / ".cloudflared/config.yml").exists() or (Path.home() / ".cloudflared/config.yaml").exists():
            raise RuntimeError("Use an isolated Windows account without an existing tunnel configuration.")
        command = [str(exe), "tunnel", "--no-autoupdate", "--protocol", "http2",
                   "--metrics", "127.0.0.1:0", "--url", f"http://127.0.0.1:{self.sock.getsockname()[1]}"]
        email = os.getenv("DAFTAR_PILOT_EMAIL", "").strip()
        if email:
            if not re.fullmatch(r"[a-zA-Z0-9._+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", email):
                raise RuntimeError("Use one exact email address for DAFTAR_PILOT_EMAIL.")
            command.extend(["--allowed-mail", email])
        return command

    def openssh(self, root):
        # Pin the published server key. Never offer the host user's SSH identities.
        trust = root / "relay.key"
        trust.write_text("localhost.run ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAILVqOuSMnyeGDVO1lG6EaG5In/dXABCchhmHKkuRU2s9\n",
                         encoding="ascii")
        ssh = Path(os.environ["WINDIR"]) / "System32/OpenSSH/ssh.exe"
        return [str(ssh), "-F", "NUL", "-T", "-o", "StrictHostKeyChecking=yes",
                "-o", f'UserKnownHostsFile="{trust.as_posix()}"', "-o", "GlobalKnownHostsFile=none",
                "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "IdentitiesOnly=yes",
                "-o", "IdentityFile=none", "-o", "IdentityAgent=none", "-o", "BatchMode=yes",
                "-o", "ServerAliveInterval=20", "-o", "ExitOnForwardFailure=yes",
                "-R", f"80:127.0.0.1:{self.sock.getsockname()[1]}", "nokey@localhost.run"]

    def open(self, root, engine=None, *, relay="cloudflare"):
        if not (REPO / "web/dist/index.html").exists():
            raise RuntimeError("Build the web client first. See docs/pilot.md.")
        if relay not in {"cloudflare", "localhost.run"}:
            raise ValueError("Unknown relay")
        ssh = relay == "localhost.run"
        if ssh and os.getenv("DAFTAR_PILOT_EMAIL"):
            raise RuntimeError("The email restriction requires Cloudflare.")
        command = self.openssh(root) if ssh else self.cloudflare()
        # Do not give the tunnelling process the provider credentials.
        safe = {k: v for k, v in os.environ.items() if k.upper() in {
            "USERPROFILE", "WINDIR", "SYSTEMROOT", "TMP", "TEMP", "LOCALAPPDATA", "PROGRAMDATA", "PATH"}}
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        env=safe, creationflags=subprocess.CREATE_NO_WINDOW)
        hosts = queue.Queue()
        def monitor():
            pattern = rb"https://([a-z0-9-]+\.app\.lhr\.life)\b" if ssh else rb"https://([a-z0-9-]+\.trycloudflare\.com)\b"
            first = None
            for line in self.process.stdout:
                match = re.search(pattern, line)
                if match:
                    if first and first != match[1]:
                        break  # Domain rotated. Require fresh sign-in on a new launch.
                    first = match[1]
                    hosts.put(first.decode())
                    if ssh:
                        self.ready.set()
                if b"Registered tunnel connection" in line:
                    self.ready.set()
            self.closed.set()
        threading.Thread(target=monitor, daemon=True).start()
        try:
            host = hosts.get(timeout=40)
        except queue.Empty:
            raise RuntimeError("Could not obtain a private link. Check the connection and restart.") from None
        self.pilot = Pilot(root, host)
        app = create_app(pilot=self.pilot, engine=engine)
        self.server = uvicorn.Server(uvicorn.Config(
            app, proxy_headers=False, server_header=False, access_log=False, log_config=None,
            limit_concurrency=12, timeout_keep_alive=5, ws="none"))
        threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]}, daemon=True).start()
        deadline = time.monotonic() + 40
        while not (self.server.started and self.ready.is_set()):
            if time.monotonic() >= deadline or self.closed.is_set():
                raise RuntimeError("Tunnel failed to connect. Close and restart the pilot.")
            time.sleep(.2)
        url = "https://" + host
        # Show the link only once it works from the internet. New Cloudflare links can take minutes.
        import httpx
        locked = not ssh and bool(os.getenv("DAFTAR_PILOT_EMAIL", "").strip())
        deadline = time.monotonic() + LINK_WAIT
        while True:
            try:
                response = httpx.get(url + "/api/reachable", timeout=8, trust_env=False, follow_redirects=False)
            except httpx.HTTPError:
                response = None
            if link_state(response, self.pilot.proof, locked) == "ready":
                break
            left = int(deadline - time.monotonic())
            if left <= 0:
                raise RuntimeError("The new link is not reachable yet. Close, wait a few minutes and start again. "
                                   "Check www.cloudflarestatus.com for problems.")
            self.waiting = f"Waiting for the link to go live ({left // 60}:{left % 60:02d} left). Do not send it yet."
            if self.closed.wait(5):
                raise RuntimeError("The temporary connection closed.")
        return url

    def stop(self):
        self.closed.set()
        if self.pilot:
            self.pilot.revoke()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        if self.server:
            self.server.should_exit = True
        else:
            self.sock.close()


def main(*, start_now=False, on_ready=None):
    import msvcrt
    import tkinter as tk
    from tkinter import messagebox, ttk
    root = Path(os.environ["LOCALAPPDATA"]) / "DaftarPilot" / "reviewer"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "pilot.lock").open("a+b")
    win = tk.Tk()
    win.title("Daftar | Private lawyer trial")
    win.resizable(False, False)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        messagebox.showerror("Already open", "Use the existing Daftar host window.")
        return
    tunnel = Tunnel()
    status, link, password, stats = [tk.StringVar() for _ in range(4)]
    status.set("Select a provider to start the private trial.")
    frame = ttk.Frame(win, padding=24)
    frame.pack()
    ttk.Label(frame, text="Private lawyer trial", font=("Segoe UI", 19)).pack(anchor="w")
    ttk.Label(frame, text="Host only   /   Do not share this window", foreground="#966021").pack(anchor="w")
    ttk.Label(frame, text="Cloudflare carries the traffic and Anthropic processes the research.\n"
              "Only the invited email address can open the link.",
              padding=(0,12,0,4)).pack(anchor="w")
    choices = ttk.Frame(frame)
    choices.pack(fill="x")
    ttk.Label(frame, text="1    Send the link and username   lawyer", padding=(0,16,0,5)).pack(anchor="w")
    ttk.Entry(frame, textvariable=link, state="readonly", width=68).pack(fill="x")
    ttk.Label(frame, text="2    Share this password separately, for example by phone", padding=(0,14,0,5)).pack(anchor="w")
    box = ttk.Entry(frame, textvariable=password, state="readonly", show="●")
    box.pack(fill="x")
    reveal = tk.BooleanVar()
    ttk.Checkbutton(frame, text="Reveal password", variable=reveal,
                    command=lambda: box.configure(show="" if reveal.get() else "●")).pack(anchor="w")
    ttk.Label(frame, text="3    Enter the six digits your friend reads to you", padding=(0,14,0,5)).pack(anchor="w")
    row = ttk.Frame(frame)
    row.pack(fill="x")
    digits = ttk.Entry(row, width=13, font=("Consolas", 15))
    digits.pack(side="left")

    def confirm():
        code = digits.get().strip()
        digits.delete(0, "end")
        if not re.fullmatch("[0-9]{6}", code) or not tunnel.pilot.approve(code):
            messagebox.showwarning("No match", "Ask your friend to check the current number.")

    approve = ttk.Button(row, text="Approve this browser", command=confirm, state="disabled")
    approve.pack(side="left", padx=8)
    def decline():
        with tunnel.pilot.lock:
            if tunnel.pilot.state() == "pending":
                tunnel.pilot.token = tunnel.pilot.code = None
    deny = ttk.Button(row, text="Deny", command=decline, state="disabled")
    deny.pack(side="left")
    ttk.Label(frame, textvariable=status, foreground="#116052", padding=(0,16,0,5)).pack(anchor="w")
    ttk.Label(frame, textvariable=stats).pack(anchor="w")
    ttk.Label(frame, text="Client files are stored encrypted on this PC, readable only from this Windows account.\n"
              "This link expires in 8 hours. Closing ends access. Erase the trial when it is over.",
              padding=(0,12)).pack(anchor="w")

    def close():
        try:
            tunnel.stop()
        finally:
            # An interrupted research thread must not continue issuing calls.
            os._exit(0)
    ttk.Button(frame, text="Revoke access and stop", command=close).pack(fill="x", pady=6)
    win.protocol("WM_DELETE_WINDOW", close)
    notices = queue.Queue()
    def start(relay):
        try:
            from .llm import Models
            from .pilot import MODEL
            from .config import KNOWLEDGE, MODEL1_BUNDLE, MODEL2_BUNDLE, MODEL3_BUNDLE
            models = Models()
            if set(models.names.values()) != {MODEL} or not 0 < models.max_tokens <= 32000:
                raise RuntimeError("Review the pilot model and pricing first. See docs/pilot.md.")
            if not KNOWLEDGE.is_file() or not all((p / "model.safetensors").is_file()
                    for p in (MODEL1_BUNDLE, MODEL2_BUNDLE, MODEL3_BUNDLE)):
                raise RuntimeError("Missing trained model or library. See docs/pilot.md.")
            if tracing():
                raise RuntimeError("Turn off LangSmith tracing. Client material must not leave for a tracing service.")
            notices.put(tunnel.open(root, relay=relay))
        except Exception as exc:
            notices.put(str(exc) if type(exc) is RuntimeError else "Startup failed. Check local configuration.")
    def launch(relay):
        for button in choices.winfo_children():
            button.configure(state="disabled")
        status.set("Checking the temporary link via " + relay + "…")
        threading.Thread(target=start, args=(relay,), daemon=True).start()
    # Real client files: only Cloudflare, and only for the invited reviewer's email address.
    if os.getenv("DAFTAR_PILOT_EMAIL", "").strip():
        ttk.Button(choices, text="Start via Cloudflare", command=lambda: launch("cloudflare")).pack(side="left")
        if start_now:
            win.after_idle(lambda: launch("cloudflare"))
    else:
        status.set("Add DAFTAR_PILOT_EMAIL=<your friend's email> to .env, then restart.")
    end = time.monotonic() + MAX_HOURS * 3600
    def tick():
        try:
            result = notices.get_nowait()
        except queue.Empty:
            result = None
        if result:
            if not result.startswith("https://"):
                tunnel.stop()
                messagebox.showerror("Pilot unavailable", result)
                close()
            link.set(result)
            password.set(tunnel.pilot.password)
            if on_ready is not None:
                on_ready(result, tunnel.pilot.password)
        if time.monotonic() >= end or (link.get() and (tunnel.closed.is_set() or tunnel.server.should_exit)):
            close()
        if not link.get() and tunnel.waiting:
            status.set(tunnel.waiting)
        if link.get():
            gate = tunnel.pilot
            state = gate.state()
            if state == "closed":
                close()
            approve.configure(state="normal" if state == "pending" else "disabled")
            deny.configure(state="normal" if state == "pending" else "disabled")
            minutes = int((end-time.monotonic())/60)
            status.set(f"Browser {state}   /   {minutes} minutes left on link")
            try:
                u = gate.meter.status()
                stats.set(f"Today    {u['cases']} cases    {u['calls']} API calls    "
                          f"USD {u['cost']/1e6:.2f} of 10 estimated incl. holds")
            except (OSError, sqlite3.Error):
                close()
        win.after(750, tick)
    tick()
    win.mainloop()


def erase(root=None):
    """Permanently delete the reviewer's trial data. Run from a console while the host window is closed."""
    import shutil
    import msvcrt
    from .pilot_vault import KEY_FILE
    root = root or Path(os.environ["LOCALAPPDATA"]) / "DaftarPilot" / "reviewer"
    if not root.exists():
        print("No trial data found.")
        return
    lock = (root / "pilot.lock").open("a+b")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("Close the Daftar host window first.")
        return
    print(f"This permanently deletes every case, document, report and note in\n  {root}\n"
          "It cannot be undone. Type ERASE to continue.")
    if input("> ").strip() != "ERASE":
        print("Nothing was deleted.")
        return
    # Destroy the key first: any copy left in a backup or the recycle bin stays unreadable.
    key = root / KEY_FILE
    if key.exists():
        key.write_bytes(os.urandom(key.stat().st_size))
        key.unlink()
    lock.close()
    shutil.rmtree(root)
    print("Trial data erased.")


def tracing():
    names = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2")
    return any(os.getenv(name, "").strip().lower() in {"1", "true", "yes"} for name in names)


if __name__ == "__main__":
    import sys
    erase() if "--erase" in sys.argv[1:] else main(start_now="--start" in sys.argv[1:])
