#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
R=$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies
export PATH=$R/python/bin:$R/bin/override:$PATH
for pass in 1 2 3; do
 python3 scripts/build_word.py
 soffice --headless --convert-to pdf --outdir . 硕士论文初稿.docx
 if python3 scripts/pages_v40.py; then exit 0; fi
done
exit 1
