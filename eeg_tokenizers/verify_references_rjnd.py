"""
Deterministic reference verifier for the RJND manuscript (Paper 2).

Parses every \\bibitem in writing/paper_rjnd_body.tex and resolves it
PROGRAMMATICALLY against authoritative APIs (Crossref REST + arXiv), then does a
field-by-field diff. This is a tool, not an LLM judgment: given the same inputs
it returns the same verdicts.

Checks per reference (deterministic):
  * authoritative first-author surname must appear in the manuscript entry
    (catches wrong-author errors like Wang->Zhang, Oliveira->Klymenko);
  * authoritative publication year must be among the years in the entry;
  * title token overlap (Jaccard on significant words) between the authoritative
    title and the manuscript entry.

Resolution order: explicit DOI in entry -> Crossref /works/{DOI}; else explicit
arXiv id -> arXiv API; else Crossref bibliographic top-1 (gated by title overlap).

Output: writing/audit/references_report_deterministic.json

    python -m eeg_tokenizers.verify_references_rjnd
"""
from __future__ import annotations
import json
import re
import ssl
import time
import unicodedata
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path


def deaccent(s: str) -> str:
    """Fold diacritics and TeX accent artifacts so 'Götz'/'G\\\"otz'/'Gotz' compare equal."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()

BODY = Path(__file__).resolve().parent.parent / "writing" / "paper_rjnd_body.tex"
AUDIT = Path(__file__).resolve().parent.parent / "writing" / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)
import os
# Crossref etiquette asks for a contact mailto; set CROSSREF_MAILTO to your email.
UA = {"User-Agent": f"rjnd-reference-verify/1.0 (mailto:{os.environ.get('CROSSREF_MAILTO', 'anonymous@example.com')})"}
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

STOP = set("a an the of for and to in on with without via using over from into "
           "is are be as at by based novel using towards toward learning model "
           "models data networks network".split())


def _get(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                  timeout=timeout, context=CTX).read().decode("utf-8", "replace")


def strip_tex(s: str) -> str:
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textsf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[\"'^`~=.]", "", s)      # TeX accents: delete, keep base letter (G\"otz -> Gotz)
    s = re.sub(r"\\,", " ", s)               # thin space
    s = s.replace("\\&", "&").replace("~", " ")
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = s.replace("{", " ").replace("}", " ").replace("--", "-")
    return re.sub(r"\s+", " ", s).strip()


def toks(title: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", (title or "").lower())
            if w not in STOP and len(w) > 2}


def title_overlap(auth_title: str, entry_text: str) -> float:
    at = toks(auth_title)
    if not at:
        return 0.0
    et = set(re.findall(r"[a-z0-9]+", entry_text.lower()))
    return len(at & et) / len(at)


def parse_bibitems(text: str):
    # split on \bibitem{key}
    out = []
    for m in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\\end\{thebibliography\})",
                         text, re.S):
        key, raw = m.group(1), m.group(2).strip()
        clean = strip_tex(raw)
        doi = None
        dm = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", raw)
        if dm:
            doi = dm.group(0).rstrip(".")
        ax = None
        am = re.search(r"arXiv:\s*([0-9]{4}\.[0-9]{4,5})", raw, re.I)
        if am:
            ax = am.group(1)
        years = re.findall(r"\b(19|20)\d{2}\b", raw)
        years = [int(y + z) for y, z in re.findall(r"\b(19|20)(\d{2})\b", raw)]
        out.append({"key": key, "raw": raw, "clean": clean, "doi": doi,
                    "arxiv": ax, "years": years})
    return out


def crossref_by_doi(doi):
    d = json.loads(_get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"))["message"]
    return _norm_crossref(d)


def crossref_by_bib(query):
    url = ("https://api.crossref.org/works?rows=1&query.bibliographic="
           + urllib.parse.quote(query[:400]))
    items = json.loads(_get(url))["message"]["items"]
    return _norm_crossref(items[0]) if items else None


def _norm_crossref(d):
    auth = d.get("author", []) or []
    first = (auth[0].get("family") if auth else "") or ""
    yr = None
    for k in ("published-print", "published-online", "issued", "created"):
        if d.get(k, {}).get("date-parts"):
            yr = d[k]["date-parts"][0][0]; break
    return {"source": "crossref", "id": d.get("DOI", ""),
            "title": (d.get("title") or [""])[0], "first_author": first,
            "year": yr, "container": (d.get("container-title") or [""])[0],
            "volume": d.get("volume"), "issue": d.get("issue"),
            "page": d.get("page"), "n_authors": len(auth)}


def _arxiv_parse_first_entry(xml):
    em = re.search(r"<entry>(.*?)</entry>", xml, re.S)
    if not em:
        return None
    blk = em.group(1)
    tm = re.search(r"<title>(.*?)</title>", blk, re.S)
    title = re.sub(r"\s+", " ", tm.group(1)).strip() if tm else ""
    names = re.findall(r"<name>(.*?)</name>", blk, re.S)
    first = names[0].split()[-1] if names else ""
    idm = re.search(r"<id>http://arxiv.org/abs/([0-9]+\.[0-9]+)", blk)
    ym = re.search(r"<published>(\d{4})", blk)
    return {"source": "arxiv", "id": f"arXiv:{idm.group(1)}" if idm else "arXiv",
            "title": title, "first_author": first,
            "year": int(ym.group(1)) if ym else None,
            "container": "arXiv preprint", "volume": None, "issue": None,
            "page": None, "n_authors": len(names)}


def arxiv_by_id(axid):
    return _arxiv_parse_first_entry(
        _get(f"http://export.arxiv.org/api/query?id_list={axid}&max_results=1"))


def arxiv_by_title(entry_clean):
    words = [w for w in re.findall(r"[A-Za-z0-9]+", entry_clean) if w.lower() not in STOP][:12]
    q = urllib.parse.quote("all:" + " ".join(words))
    return _arxiv_parse_first_entry(
        _get(f"http://export.arxiv.org/api/query?search_query={q}&max_results=1"))


def verify(e):
    key = e["key"]
    if key == "paper1" or "under review" in e["raw"].lower():
        return {"key": key, "verdict": "CORRECT", "id": "", "confidence": "high",
                "checks": {}, "note": "author self-citation, under review, DOI-less by design"}
    # ---- resolve: prefer explicit DOI/arXiv id; else best of Crossref-bib + arXiv-title
    strong = bool(e["doi"] or e["arxiv"])
    cands = []
    try:
        if e["doi"]:
            cands.append(crossref_by_doi(e["doi"]))
        if e["arxiv"]:
            cands.append(arxiv_by_id(e["arxiv"]))
        if not strong:
            for fn in (crossref_by_bib, arxiv_by_title):
                try:
                    c = fn(e["clean"])
                    if c:
                        cands.append(c)
                except Exception:  # noqa: BLE001
                    pass
    except Exception as ex:  # noqa: BLE001
        return {"key": key, "verdict": "ERROR", "id": "", "confidence": "low",
                "checks": {}, "note": f"lookup failed: {ex!r}"[:160]}
    cands = [c for c in cands if c]
    if not cands:
        return {"key": key, "verdict": "UNRESOLVED", "id": "", "confidence": "low",
                "checks": {}, "note": "no authoritative match from Crossref or arXiv"}
    # choose the candidate with the highest title overlap with the entry
    auth = max(cands, key=lambda c: title_overlap(c["title"], e["clean"]))
    ov = title_overlap(auth["title"], e["clean"])
    entry_deacc = deaccent(e["clean"])
    surname_ok = bool(auth["first_author"]) and deaccent(auth["first_author"]) in entry_deacc
    # year tolerance: arXiv preprint year may be conference-year - 1
    yr_set = set(e["years"])
    year_ok = None
    if auth["year"]:
        year_ok = auth["year"] in yr_set or (auth["year"] + 1) in yr_set

    # "same work" confidence: DOI/arXiv id in entry, OR high title overlap corroborated
    # by a matching surname or year (guards against wrong Crossref bibliographic hits).
    same_work = strong or (ov >= 0.6 and (surname_ok or year_ok))
    if not same_work:
        return {"key": key, "verdict": "UNRESOLVED", "id": auth["id"], "confidence": "low",
                "checks": {"title_overlap": round(ov, 2), "first_author_present": surname_ok,
                           "year_match": year_ok}, "authoritative": auth,
                "note": "cannot deterministically confirm the same work (poorly indexed / "
                        "ambiguous match); rely on the agent audit for this entry"}
    diffs = []
    if not surname_ok:
        diffs.append(f"first-author: authoritative='{auth['first_author']}' not found in entry")
    if year_ok is False:
        diffs.append(f"year: authoritative={auth['year']} not in entry years {e['years']}")
    if ov < 0.55:
        diffs.append(f"title overlap {ov:.2f} vs authoritative='{auth['title'][:70]}'")
    verdict = "CORRECT" if not diffs else ("FIX" if (not surname_ok or year_ok is False) else "REVIEW")
    return {"key": key, "verdict": verdict, "id": auth["id"],
            "confidence": "high" if strong else "medium",
            "checks": {"first_author_present": surname_ok, "year_match": year_ok,
                       "title_overlap": round(ov, 2)}, "authoritative": auth, "diffs": diffs}


def main():
    entries = parse_bibitems(BODY.read_text(encoding="utf-8"))
    print(f"Parsed {len(entries)} bibitems", flush=True)
    results = []
    for i, e in enumerate(entries):
        r = verify(e)
        results.append(r)
        line = (f"  [{r['verdict']:9s}] {r['key']:22s} {r.get('id','')[:34]} "
                f"{'; '.join(r.get('diffs', []))[:90]}")
        print(line.encode("ascii", "replace").decode("ascii"), flush=True)
        time.sleep(0.4)  # polite Crossref/arXiv rate
    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    (AUDIT / "references_report_deterministic.json").write_text(
        json.dumps({"n": len(entries), "counts": counts, "references": results}, indent=2))
    print("\n=== deterministic reference verdicts:", counts, "===")
    print("wrote writing/audit/references_report_deterministic.json")


if __name__ == "__main__":
    main()
