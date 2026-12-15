"""Check source identity separately from the legal effect of an authority."""
import sqlite3
from datetime import date

from .knowledge.store import Knowledge


def inspect_authority(source, jurisdiction, library=None, as_of=None):
    library = library or Knowledge()
    meta = source.get("provenance") or {}
    ref = meta.get("ref")
    warnings = []
    if not ref:
        return dict(matched=None, warnings=["Legacy source. Verify the original and legal status independently."])
    try:
        row = library.show(ref)
        text = source["text"]
        if not text.strip() or (text not in row["text"] if source.get("truncated") else text != row["text"]):
            raise ValueError("passage mismatch")
        if any(meta.get(k) != row[k] for k in ("kind", "court", "jurisdiction", "date", "first", "last")):
            raise ValueError("metadata mismatch")
        if row["date"] and row["date"] > (as_of or date.today().isoformat()):
            raise ValueError("later source")
        if not row["date"]:
            warnings.append("Source date unknown.")
        region = (jurisdiction or "").strip().lower()
        if not row["jurisdiction"] or (region and row["jurisdiction"].lower() not in ("federal", region)):
            warnings.append("Check territorial applicability.")
        if row["kind"] == "judgment":
            warnings.append("Confirm precedential weight and subsequent treatment.")
        else:
            versions = library.versions(row["family"])
            if any(v["date"] and row["date"] and v["date"] > row["date"] for v in versions):
                warnings.append("A later edition is indexed.")
            with library.connect() as db:
                uid = library.lookup(db, ref)["id"]
                if db.execute("SELECT 1 FROM links WHERE dst=? AND relation='amendment_target_candidate'",
                              (uid,)).fetchone():
                    warnings.append("Possible amending instrument indexed.")
            warnings.append("Confirm commencement, amendments and repeal at the relevant date.")
        if source.get("truncated"):
            warnings.append("Only an excerpt was assessed.")
        return dict(matched=True, ref=ref, warnings=warnings)
    except (OSError, ValueError, KeyError, sqlite3.Error):
        return dict(matched=False, ref=ref, warnings=["Source unavailable, inconsistent or later than the review date."])
