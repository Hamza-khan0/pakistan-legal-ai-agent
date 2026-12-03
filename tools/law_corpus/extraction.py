"""Extract physical PDF pages and recover failed text layers locally with OCR."""

import csv
import io
import math
import os
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pymupdf

from .common import normalize_page, sha256, write_jsonl


EXTRACTION_REVISION = 2
ENGLISH_FUNCTION_WORDS = set(
    "a an and are as at be been being by for from had has have in into is it its "
    "may no not of on or shall should so than that the their them these they this "
    "those to under upon was were where which who will with would".split()
)
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
CONTENTS = re.compile(r"^(?:table of )?contents[.:]?$|^arrangement of (?:sections|articles|rules)[.:]?$", re.I)
PAGE_COUNTER = re.compile(r"(?:page\s+)?(\d{1,4})(?:\s+of\s+\d{1,4})?", re.I)


def is_arabic_letter(c: str) -> bool:
    return "\u0600" <= c <= "\u08ff" or "\ufb50" <= c <= "\ufdff" or "\ufe70" <= c <= "\ufeff"


def text_signal(text: str) -> dict:
    words = WORD.findall(text)
    letters = sum(map(len, words))
    usable_words = sum(len(word) >= 2 for word in words)
    arabic = sum(is_arabic_letter(c) for word in words for c in word)
    visible = sum(not c.isspace() for c in text)
    damaged = sum(c == "\ufffd" or unicodedata.category(c) == "Co" for c in text)
    damaged += sum(len(match) for match in re.findall(r"\(cid:\d+\)", text, re.I))
    english_hits = sum(word.lower() in ENGLISH_FUNCTION_WORDS for word in words if word.isascii())
    # OCR layers that map Urdu marks to Latin glyphs tend to have a great deal
    # of punctuation with almost no ordinary English connective words.
    looks_garbled = (
        arabic < 12 and len(words) >= 24 and english_hits / len(words) < 0.06
        and (letters / max(visible, 1) < 0.66 or usable_words / len(words) < 0.58)
    )
    usable = letters >= 20 and usable_words >= 4 and damaged <= max(2, visible * 0.018)
    return {
        "letters": letters, "arabic": arabic, "usable_words": usable_words,
        "english_hits": english_hits, "garbled": looks_garbled, "usable": usable and not looks_garbled,
    }


def script_hint(signal: dict) -> str:
    arabic = signal["arabic"]
    remaining_letters = signal["letters"] - arabic
    if arabic >= 15 and remaining_letters >= 20 and arabic / signal["letters"] >= 0.08:
        return "mixed_arabic_script"
    if arabic >= 10:
        return "arabic_script"
    return "latin_or_other" if remaining_letters else "undetermined"


def sidecar_pages(payload: bytes | None, page_count: int) -> tuple[list[str], str]:
    if payload is None:
        return [], "absent"
    try:
        parts = payload.decode("utf-8-sig").split("\f")
    except UnicodeDecodeError:
        return [], "invalid_utf8"
    # pdftotext appends one terminal form feed; empty physical pages remain.
    if len(parts) == page_count + 1 and not parts[-1].strip():
        parts.pop()
    return (parts, "aligned") if len(parts) == page_count else ([], "page_count_mismatch")


def choose_text(native: str, supplied: str) -> tuple[str, str, dict]:
    native_signal = text_signal(native)
    supplied_signal = text_signal(supplied)
    if supplied_signal["usable"] and (
        not native_signal["usable"] or (
            supplied_signal["letters"] >= native_signal["letters"] * 0.90
            and supplied_signal["arabic"] >= native_signal["arabic"] * 0.90
        )
    ):
        return supplied, "supplied_text", supplied_signal
    if native_signal["usable"] or native_signal["letters"] >= supplied_signal["letters"]:
        return native, "pdf_text", native_signal
    return supplied, "supplied_text", supplied_signal


def ink_fraction(page: pymupdf.Page) -> float:
    preview = page.get_pixmap(dpi=48, colorspace=pymupdf.csGRAY, alpha=False)
    histogram = Counter(preview.samples)
    return sum(histogram[value] for value in range(185)) / max(preview.width * preview.height, 1)


def parse_ocr(tsv: str) -> tuple[str, float]:
    """Rebuild lines while keeping Tesseract's detected paragraph and block order."""
    lines = []
    last_line = None
    confidences = []
    records = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    if not set(records.fieldnames or ()).issuperset({"level", "block_num", "par_num", "line_num", "conf", "text"}):
        raise RuntimeError("Tesseract did not return TSV word records")
    for row in records:
        word = (row.get("text") or "").strip()
        if row.get("level") != "5" or not word:
            continue
        line_id = (row["block_num"], row["par_num"], row["line_num"])
        if last_line != line_id:
            if last_line and last_line[:2] != line_id[:2]:
                lines.append([])
            lines.append([])
            last_line = line_id
        lines[-1].append(word)
        confidences.append(float(row["conf"]))
    text = normalize_page("\n".join(" ".join(line) for line in lines))
    return text, round(sum(confidences) / len(confidences), 1) if confidences else 0.0


def render_for_ocr(page: pymupdf.Page) -> tuple[bytes, int]:
    # Limit raster size even for unusually large or malformed page dimensions.
    dpi = max(48, min(160, math.floor(72 * math.sqrt(2_700_000 / max(page.rect.get_area(), 1)))))
    pixels = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    return pixels.tobytes("png"), dpi


def run_ocr(pixels: bytes, dpi: int, config: dict, language: str, layout: str = "3") -> tuple[str, float]:
    result = subprocess.run(
        [config["tesseract"], "stdin", "stdout", "--tessdata-dir", config["tessdata_dir"],
         "--dpi", str(dpi), "-l", language, "--psm", layout, "-c", "tessedit_create_tsv=1"],
        input=pixels, capture_output=True, check=True, timeout=60,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    return parse_ocr(result.stdout.decode("utf-8", errors="replace"))


def read_page(page: pymupdf.Page, supplied: str, config: dict) -> dict:
    native = normalize_page(page.get_text("text", sort=True))
    text, method, signal = choose_text(native, normalize_page(supplied))
    quality = "usable" if signal["usable"] else "review"
    ocr_language = None
    confidence = None
    reasons = []
    if not signal["usable"]:
        try:
            ink = ink_fraction(page)
            if ink < 0.0015 and signal["letters"] < 8:
                quality = "likely_blank"
            elif not config["tesseract"]:
                reasons.append("ocr_unavailable")
            else:
                ocr_language = "urd+eng" if signal["arabic"] >= 10 or signal["garbled"] else "eng"
                pixels, dpi = render_for_ocr(page)
                recovered, confidence = run_ocr(pixels, dpi, config, ocr_language)
                recovered_signal = text_signal(recovered)
                if (
                    ink >= 0.012 and (
                        not recovered_signal["usable"] or confidence < 62
                        or (ocr_language == "eng" and recovered_signal["letters"] > 60
                            and recovered_signal["english_hits"] < 2)
                    )
                ):
                    language = "urd+eng"
                    layout = "11" if ocr_language == language else "3"
                    alternative, alternative_confidence = run_ocr(pixels, dpi, config, language, layout=layout)
                    alternative_signal = text_signal(alternative)
                    if (
                        (alternative_signal["usable"], alternative_confidence)
                        > (recovered_signal["usable"], confidence)
                    ):
                        recovered, confidence = alternative, alternative_confidence
                        recovered_signal, ocr_language = alternative_signal, language
                if recovered_signal["usable"] or recovered_signal["letters"] > signal["letters"]:
                    text, method, signal = recovered, "tesseract_ocr", recovered_signal
                if method == "tesseract_ocr" and signal["usable"] and confidence >= 70:
                    quality = "usable"
                elif method == "tesseract_ocr":
                    reasons.append("low_ocr_confidence_or_sparse_text")
                else:
                    reasons.append("no_reliable_ocr_recovery")
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as error:
            reasons.append(f"page_recovery_error:{type(error).__name__}")
        if quality == "review" and not reasons:
            reasons.append("insufficient_text_signal")
    return {
        "page": page.number + 1,
        "text": text,
        "extraction": method if text else "none",
        "quality": quality,
        "reasons": reasons,
        "script": script_hint(signal),
        "ocr_languages": ocr_language,
        "ocr_confidence": confidence,
    }


def drop_running_counters(pages: list[dict]):
    """Remove isolated running numbers only when the document establishes a sequence."""
    edges = ("header", "footer")
    candidates = {edge: {} for edge in edges}
    for record in pages:
        lines = record["text"].splitlines()
        if len(lines) < 3:
            continue
        for edge, value in zip(edges, (lines[0], lines[-1])):
            match = PAGE_COUNTER.fullmatch(value)
            if match:
                number = int(match[1])
                candidates[edge][record["page"]] = (number - record["page"], value)
    for edge in edges:
        offsets = Counter(offset for offset, _ in candidates[edge].values())
        sustained = {offset for offset, count in offsets.items() if count >= max(4, len(pages) * 0.65)}
        for record in pages:
            candidate = candidates[edge].get(record["page"])
            if candidate and candidate[0] in sustained:
                lines = record["text"].splitlines()
                record["text"] = "\n".join(lines[1:] if edge == "header" else lines[:-1]).strip()
                record.setdefault("removed_running_counters", {})[edge] = candidate[1]


def detect_navigation(pages: list[dict]):
    # Clear standalone headings flag the page. Retain all the text for inspection.
    for record in pages:
        headings = [line for line in record["text"].splitlines() if line][:12]
        record["navigation_candidate"] = any(CONTENTS.fullmatch(line) for line in headings)


def extract_document(job: dict) -> dict:
    path = Path(job["cache_path"])
    if path.exists():
        return {"document_id": job["document_id"], "cached": True}
    with ZipFile(job["archive_path"]) as archive:
        payload = archive.read(job["pdf_member"])
        if sha256(payload) != job["pdf_sha256"]:
            raise ValueError(f"PDF checksum differs from the archive index: {job['pdf_member']}")
        text_member = job["text_member"]
        sidecar = archive.read(text_member) if text_member else None
        if sidecar is not None and sha256(sidecar) != job["text_sha256"]:
            raise ValueError(f"Text checksum changed during intake: {text_member}")

    pymupdf.TOOLS.mupdf_display_errors(False)
    with pymupdf.open(stream=payload, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError(f"Encrypted PDF needs a password: {job['pdf_member']}")
        supplied, alignment = sidecar_pages(sidecar, len(document))
        pages = [
            read_page(page, supplied[page.number] if supplied else "", job["ocr_config"])
            for page in document
        ]
        if not pages:
            raise ValueError(f"PDF has no pages: {job['pdf_member']}")
    drop_running_counters(pages)
    detect_navigation(pages)
    write_jsonl(path, [{"page_count": len(pages), "sidecar_alignment": alignment}, *pages])
    return {"document_id": job["document_id"], "cached": False}
