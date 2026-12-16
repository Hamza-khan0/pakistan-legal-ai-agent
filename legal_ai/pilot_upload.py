"""Restricted pilot intake. Scan before parsing and keep rejected bytes out of cases."""
import io
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import zipfile

from fastapi import HTTPException

SCAN = threading.BoundedSemaphore(1)


def defender(path):
    exe = Path(os.environ["ProgramFiles"]) / "Windows Defender" / "MpCmdRun.exe"
    job = subprocess.run([str(exe), "-Scan", "-ScanType", "3", "-File", str(path),
                          "-DisableRemediation", "-ReturnHR"],
                         timeout=60, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    if job.returncode or not path.exists():
        raise RuntimeError("Unconfirmed scan")


def validate(payload, ext):
    if ext in {".txt", ".md"}:
        text = payload.decode("utf-8-sig")
        if "\0" in text or len(text) > 200_000 or not text.strip():
            raise ValueError
    elif ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            files = z.infolist()
            if len(files) > 600 or sum(i.file_size for i in files) > 40 * 1024**2:
                raise ValueError
            names = set()
            for entry in files:
                name = entry.filename.lower()
                if (name in names or name.startswith("/") or ".." in name.split("/") or "\\" in name
                        or entry.flag_bits & 1 or name.endswith((".bin", ".exe", ".js"))
                        or "/embeddings/" in name or "/activex/" in name):
                    raise ValueError
                names.add(name)
            if "word/document.xml" not in names or b"macroenabled" in z.read("[Content_Types].xml").lower():
                raise ValueError
            if z.testzip():
                raise ValueError
    elif ext == ".pdf":
        import fitz
        if not payload.startswith(b"%PDF-"):
            raise ValueError
        with fitz.open(stream=payload, filetype="pdf") as pdf:
            if pdf.needs_pass or not 1 <= len(pdf) <= 80 or pdf.embfile_count():
                raise ValueError
            for page in pdf:
                if not (0 < page.rect.width <= 1700 and 0 < page.rect.height <= 1700):
                    raise ValueError
    elif ext in {".jpg", ".jpeg", ".png"}:
        from PIL import Image
        with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG")) as image:
            expected = "PNG" if ext == ".png" else "JPEG"
            if image.format != expected or image.width * image.height > 20_000_000 or image.n_frames != 1:
                raise ValueError
            image.verify()
    else:
        raise ValueError


def inspect_upload(pilot, name, payload):
    if not SCAN.acquire(blocking=False):
        raise HTTPException(429, "A document is being checked. Try again shortly.")
    try:
        ext = Path(name).suffix.lower()
        try:
            with tempfile.TemporaryDirectory(dir=pilot.root) as folder:
                path = Path(folder) / ("upload" + ext)
                path.write_bytes(payload)
                (pilot.scanner or defender)(path)
        except Exception:
            raise HTTPException(422, "Scan did not clear this file. Ask the host to check Defender.") from None
        try:
            validate(payload, ext)
        except Exception:
            raise HTTPException(422, "Invalid, protected or oversized document. Use a simple, unlocked file.") from None
    finally:
        SCAN.release()
