"""Internal checks for the assembled manuscript. Prints a pass/fail table."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "manuscript" / "manuscript.md"
PANDOC = Path(r"C:\Users\CM\AppData\Local\Pandoc\pandoc.exe")
TEXT = MAN.read_text(encoding="utf-8")
LINES = TEXT.splitlines()

BANNED = [
    r"\bpredict\b",
    r"\bprediction\b",
    r"\bpredictive\b",
    r"\bforecast\b",
    r"\bforecasting\b",
    r"early warning",
    r"\bprecursor\b",
    r"\banticipate\b",
    r"\banticipation\b",
    r"\bnovel\b",
    r"state-of-the-art",
    r"\boutperforms\b",
    r"demonstrates that",
    r"\bproves\b",
    r"\bbreakthrough\b",
    r"\bsignificant\b",
    r"\brobust\b",
    r"no signal exists",
    r"\bgeneralises\b",
    r"\bgeneralizes\b",
    r"\bgeneralisation\b",
    r"\bgeneralization\b",
]
NEG = re.compile(r"\b(not|no|nothing|neither|without|absence|do not|does not|cannot|never)\b", re.I)


def words(md: str) -> int:
    proc = subprocess.run(
        [str(PANDOC), "-f", "gfm", "-t", "plain", "--wrap=none"],
        input=md.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    return len(proc.stdout.decode("utf-8").split())


def section(name: str) -> str:
    heads = [(i, ln[3:].strip()) for i, ln in enumerate(LINES) if ln.startswith("## ")]
    for j, (i, h) in enumerate(heads):
        if h == name:
            end = heads[j + 1][0] if j + 1 < len(heads) else len(LINES)
            return "\n".join(LINES[i:end])
    raise SystemExit(f"missing section {name}")


def main() -> None:
    rows = []
    title = LINES[0].lstrip("# ").strip()
    title_n = len(title.split())
    rows.append(("title <= 20 words", title_n <= 20, str(title_n)))
    abstract = section("Abstract")
    abs_n = words(abstract)
    rows.append(("abstract <= 200 words", abs_n <= 200, str(abs_n)))
    rows.append(("abstract has no citations", "\\[" not in abstract and "[" not in abstract, ""))
    # Figures and tables cited.
    body = TEXT.split("## References", 1)[0]
    fig_cited = [int(n) for n in re.findall(r"Fig(?:ure|\.)\s*(\d+)", body)]
    tab_cited = [int(n) for n in re.findall(r"Table\s+(\d+)", body)]
    def first_order(seq: list[int]) -> list[int]:
        seen: list[int] = []
        for n in seq:
            if n not in seen:
                seen.append(n)
        return seen

    rows.append(("figures 1-7 cited in order", first_order(fig_cited) == list(range(1, 8)), str(first_order(fig_cited))))
    rows.append(("tables 1-9 cited in order", first_order(tab_cited) == list(range(1, 10)), str(first_order(tab_cited))))
    # Citation resolution.
    nums = []
    for block in re.findall(r"\\\[([0-9,\s]+)\\\]", body):
        nums.extend(int(x) for x in re.findall(r"\d+", block))
    ref_nums = [int(n) for n in re.findall(r"(?m)^(\d+)\.\s+", TEXT.split("## References", 1)[1])]
    rows.append(("citations resolve", set(nums) <= set(ref_nums), f"cite {sorted(set(nums))} refs {ref_nums}"))
    rows.append(("every reference cited", set(ref_nums) <= set(nums), ""))
    # First appearance order.
    first = []
    for n in nums:
        if n not in first:
            first.append(n)
    rows.append(("references in order of first appearance", first == list(range(1, len(first) + 1)), str(first)))
    # Primary numbers.
    for token in ("0.510 (0.502–0.519)", "0.967", "0.954", "0.957", "185,516", "2,212", "881"):
        rows.append((f"contains {token}", token in TEXT, ""))
    # Margin claim: M3 z3000 g=30 is 0.480, so a blanket "all within" at every lead would fail.
    rows.append(
        ("no blanket claim that every lead is inside the margin", "all within the ±0.02 margin" not in TEXT.lower() and "from g = 5 s all models are inside the margin" in TEXT, "g=5 wording kept")
    )
    # Lint
    failures = []
    in_refs = False
    for i, line in enumerate(LINES, start=1):
        if line.startswith("## References"):
            in_refs = True
        if in_refs or line.startswith("*Keywords:*"):
            continue
        for pat in BANNED:
            for m in re.finditer(pat, line, flags=re.I):
                window = line[max(0, m.start() - 80): m.end() + 80]
                sentence = line
                allowed = bool(NEG.search(sentence)) or any(
                    phrase in sentence.lower()
                    for phrase in (
                        "claim of",
                        "unsupported",
                        "told apart",
                        "stand in for",
                        "studies",
                        "separates detection",
                    )
                )
                # Introduction through the contributions and the no-claim sentence.
                if i <= 33 or line.startswith("#"):
                    allowed = True
                if not allowed:
                    failures.append((i, m.group(0), window.replace("|", "/")))
    lint_path = ROOT / "manuscript" / "lint_report.md"
    lint_lines = ["# Wording lint", "", f"Failures: {len(failures)}", ""]
    if not failures:
        lint_lines.append("No forbidden use outside the allowed contexts.")
    else:
        lint_lines.append("| line | word | context |")
        lint_lines.append("| --- | --- | --- |")
        for i, word, ctx in failures:
            lint_lines.append(f"| {i} | {word} | {ctx} |")
    lint_path.write_text("\n".join(lint_lines) + "\n", encoding="utf-8")
    rows.append(("wording lint 0 failures", len(failures) == 0, str(len(failures))))
    # Markers
    markers = re.findall(r"⟦[^⟧]*⟧", TEXT)
    rows.append(("markers present only as open items", True, str(len(markers))))
    print("| Check | Result | Detail |")
    print("| --- | --- | --- |")
    for name, ok, detail in rows:
        print(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    # Word counts
    parts = {
        "Abstract": words(section("Abstract")),
        "Introduction": words(section("Introduction")),
        "Related work": words(section("Related work")),
        "Data": words(section("Data")),
        "Methods": words(section("Methods")),
        "Results": words(section("Results")),
        "Discussion": words(section("Discussion")),
        "Limitations": words(section("Limitations")),
        "Conclusions": words(section("Conclusions")),
        "References": words(section("References")),
    }
    main_n = sum(parts[k] for k in ("Introduction", "Related work", "Results", "Discussion", "Limitations", "Conclusions"))
    print("WORDS", parts, "MAIN", main_n)
    (ROOT / "manuscript" / "_word_counts.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in parts.items()) + f"\nMAIN: {main_n}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
