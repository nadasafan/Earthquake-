"""Build the Word deliverables from manuscript/manuscript.md."""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANDOC = Path(r"C:\Users\CM\AppData\Local\Pandoc\pandoc.exe")
MAN = ROOT / "manuscript"


def pandoc(src: Path, dest: Path) -> None:
    subprocess.run(
        [
            str(PANDOC),
            str(src),
            "-f",
            "gfm",
            "-t",
            "docx",
            "--resource-path",
            str(MAN),
            "-o",
            str(dest),
        ],
        check=True,
    )


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from postprocess_docx import format_doc

    pandoc(MAN / "manuscript.md", MAN / "SEEPS_revised_v3.docx")
    format_doc(MAN / "SEEPS_revised_v3.docx")
    pandoc(MAN / "supplement" / "supplement.md", MAN / "SEEPS_supplement_v3.docx")
    format_doc(MAN / "SEEPS_supplement_v3.docx")
    pandoc(MAN / "SUPERVISOR_SUMMARY.md", MAN / "SUPERVISOR_SUMMARY.docx")
    format_doc(MAN / "SUPERVISOR_SUMMARY.docx")
    print("docx written")


if __name__ == "__main__":
    main()
