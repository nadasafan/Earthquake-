#!/bin/sh
# Rebuild the docx files. PDF conversion on this machine used Microsoft Word
# because soffice is not installed; see manuscript/BUILD_LOG.md.
cd "$(dirname "$0")/.."
python scripts/build_manuscript.py
