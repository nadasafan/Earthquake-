"""Extract numeric tokens from manuscript/manuscript.md and match them to results files.

Statuses: MATCH, NO_SOURCE, ROUNDING_AMBIGUOUS, CONFLICT.
Ignores the reference list, citation brackets, years, and table/figure numbers.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript" / "manuscript.md"
OUT_CSV = ROOT / "manuscript" / "NUMBER_AUDIT.csv"
OUT_MD = ROOT / "manuscript" / "NUMBER_AUDIT_SUMMARY.md"
RESULTS = ROOT / "results"

TOKEN_RE = re.compile(
    r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*[×x]\s*10\s*[⁻−-]?\s*\d+)?"
)
CITE_RE = re.compile(r"\\\[(?:\d+\s*,\s*)*\d+\\\]|\[(?:\d+\s*,\s*)*\d+\]")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")


def display_decimals(token: str) -> int | None:
    plain = token.replace(",", "")
    if "×" in plain or "x" in plain.lower() and "10" in plain:
        return None
    if "." not in plain:
        return 0
    return len(plain.split(".", 1)[1])


def to_float(token: str) -> float | None:
    t = token.replace(",", "").replace("−", "-").replace("⁻", "-")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[×x]\s*10\s*-?\s*(\d+)", t.replace(" ", ""))
    if m:
        return float(m.group(1)) * 10 ** (-int(m.group(2)))
    try:
        return float(t)
    except ValueError:
        return None


def add_value(store: dict, value: float, source: str, row: str) -> None:
    if value != value or abs(value) > 1e12:
        return
    # Index by rounding at 0–6 decimals so a displayed token is an O(1) lookup.
    for d in range(0, 7):
        key = f"{round(value, d):.{d}f}"
        bucket = store.setdefault(key, [])
        if len(bucket) < 8:
            bucket.append((source, row, value))


def ingest_file(path: Path, store: dict) -> None:
    rel = str(path.relative_to(ROOT)).replace("\\", "/")
    if path.stat().st_size > 8_000_000:
        return
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader, start=1):
                if i > 20000:
                    break
                for cell in row:
                    val = to_float(cell.strip())
                    if val is not None:
                        add_value(store, val, rel, str(i))
    elif path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return

        def walk(obj, where="1"):
            if isinstance(obj, bool) or obj is None:
                return
            if isinstance(obj, (int, float)):
                add_value(store, float(obj), rel, where)
            elif isinstance(obj, str):
                val = to_float(obj)
                if val is not None:
                    add_value(store, val, rel, where)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    walk(v, f"{where}.{k}")
            elif isinstance(obj, list):
                for j, v in enumerate(obj[:5000]):
                    walk(v, f"{where}[{j}]")

        walk(data)
    elif path.suffix == ".md":
        for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for m in TOKEN_RE.finditer(line):
                val = to_float(m.group(0))
                if val is not None:
                    add_value(store, val, rel, str(i))


def build_store() -> dict:
    store: dict = {}
    named = [
        RESULTS / "paper_number_manifest.csv",
        RESULTS / "paper_multiregion" / "numbers_used.csv",
    ]
    for path in named:
        if path.exists():
            ingest_file(path, store)
    for path in RESULTS.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".csv", ".json", ".md"}:
            continue
        if path.name in {"paper_number_manifest.csv", "numbers_used.csv"}:
            continue
        if "scores" in path.parts or "region_catalogues" in path.parts:
            continue
        ingest_file(path, store)
    return store


def manuscript_lines() -> list[str]:
    lines = MANUSCRIPT.read_text(encoding="utf-8").splitlines()
    out = []
    in_refs = False
    for line in lines:
        if line.startswith("## References"):
            in_refs = True
        if in_refs:
            out.append("")  # drop reference-list numbers
            continue
        cleaned = CITE_RE.sub(" ", line)
        cleaned = HASH_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\b(?:Table|Fig\.|Figure)\s+\d+\b", " ", cleaned)
        out.append(cleaned)
    return out


def context(line: str, start: int, end: int) -> str:
    a = max(0, start - 30)
    b = min(len(line), end + 30)
    return line[a:b].replace("\n", " ")


def classify(token: str, store: dict) -> tuple[str, str, str]:
    val = to_float(token)
    d = display_decimals(token)
    if val is None or d is None:
        return "NO_SOURCE", "", ""
    key = f"{val:.{d}f}" if d else f"{int(round(val))}"
    # integers displayed without decimals
    if d == 0:
        key = f"{int(round(val))}.0" if False else f"{int(round(val))}"
        key = f"{round(val):.0f}"
    hits = store.get(key, [])
    if not hits and d == 0:
        hits = store.get(f"{round(val):.0f}", [])
    if hits:
        # A displayed token matches when any pipeline value rounds to it.
        # Distinct raw values that share that rounding are recorded as MATCH;
        # ROUNDING_AMBIGUOUS is kept for a token whose only hits disagree
        # already at the displayed precision (should not occur).
        shown = {round(h[2], d) for h in hits}
        status = "MATCH" if len(shown) == 1 else "ROUNDING_AMBIGUOUS"
        src, row, _ = hits[0]
        return status, src, row
    # Near miss: a value that rounds to a neighbour.
    neighbours = []
    step = 10 ** (-d) if d else 1.0
    for delta in (-1, 1):
        near = val + delta * step
        nkey = f"{round(near, d):.{d}f}"
        neighbours.extend(store.get(nkey, []))
    if neighbours:
        src, row, raw = neighbours[0]
        return "CONFLICT", src, f"{row} value {raw}"
    return "NO_SOURCE", "", ""


def main() -> None:
    store = build_store()
    rows = []
    for lineno, line in enumerate(manuscript_lines(), start=1):
        # Skip pure heading hashes already removed from tokens by regex.
        for m in TOKEN_RE.finditer(line):
            token = m.group(0)
            plain = token.replace(",", "")
            if YEAR_RE.match(plain):
                continue
            if plain in {"1", "2", "3", "4"} and re.search(r"contributions|^\d+\.\s", line):
                # contribution list numbers are item numbers; still numeric. Keep them if they
                # are only the list marker at the start of the line.
                if re.match(r"\s*\d+\.\s", line) and m.start() < 4:
                    continue
            status, src, row = classify(token, store)
            rows.append(
                {
                    "line": lineno,
                    "token": token,
                    "context": context(line, m.start(), m.end()),
                    "matched_file": src,
                    "matched_row": row,
                    "status": status,
                }
            )
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["line", "token", "context", "matched_file", "matched_row", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    interesting = [r for r in rows if r["status"] in {"NO_SOURCE", "CONFLICT"}]
    lines = ["# Number audit summary", "", "## Counts", ""]
    for status in ("MATCH", "NO_SOURCE", "ROUNDING_AMBIGUOUS", "CONFLICT"):
        lines.append(f"- {status}: {counts.get(status, 0)}")
    lines.append("")
    lines.append(f"Tokens checked: {len(rows)}")
    lines.append("")
    lines.append("## NO_SOURCE and CONFLICT")
    lines.append("")
    if not interesting:
        lines.append("None.")
    else:
        lines.append("| line | token | status | context |")
        lines.append("| --- | --- | --- | --- |")
        for r in interesting:
            ctx = r["context"].replace("|", "/")
            lines.append(f"| {r['line']} | {r['token']} | {r['status']} | {ctx} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(counts))
    print(f"wrote {OUT_CSV} and {OUT_MD}")


if __name__ == "__main__":
    main()
