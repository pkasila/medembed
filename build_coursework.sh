#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
coursework_project=$(pwd)
coursework_python=python3
if [[ -x .venv/bin/python ]]; then
  coursework_python="$coursework_project/.venv/bin/python"
fi
"$coursework_python" write_finetuning_report.py
"$coursework_python" render_coursework_figures.py
coursework_build=$(mktemp -d "${TMPDIR:-/tmp}/medembed-coursework.XXXXXX")
trap 'rm -rf "$coursework_build"' EXIT
cp coursework.tex coursework-supplement.tex "$coursework_build/"
ln -s "$coursework_project/runs" "$coursework_build/runs"
export TEXINPUTS="$coursework_build:$coursework_project:${TEXINPUTS:-}"
cd "$coursework_build"
# Both external-document auxiliary files are local to this fresh build.
for coursework_pass in 1 2 3 4; do
  xelatex -interaction=nonstopmode -halt-on-error coursework-supplement.tex
  xelatex -interaction=nonstopmode -halt-on-error coursework.tex
done
"$coursework_python" - <<'PY'
from pathlib import Path
import re,subprocess
info=subprocess.check_output(['pdfinfo','coursework.pdf'],text=True)
pages=int(re.search(r'^Pages:\s+(\d+)',info,re.M).group(1))
if pages>60:
    raise SystemExit(f'Основной PDF содержит {pages} страниц; предел — 60. Предыдущие PDF сохранены.')
for name in ['coursework','coursework-supplement']:
    log=Path(name+'.log').read_text()
    messages=re.findall(r'^.*(?:Overfull|undefined|LaTeX Warning|Package hyperref Warning|Package xr Warning).*$',log,re.M)
    if messages:
        raise SystemExit(name+': исправьте предупреждения перед публикацией:\n'+'\n'.join(messages))
print(f'Ограничение объёма и журналы проверены: {pages} страниц.')
PY
for coursework_document in coursework coursework-supplement; do
  cp "$coursework_document".{aux,log,out} "$coursework_project/"
  if [[ -f "$coursework_document.toc" ]]; then
    cp "$coursework_document.toc" "$coursework_project/"
  fi
done
# Publish only after both PDFs pass every build and formatting check.
mv coursework-supplement.pdf "$coursework_project/coursework-supplement.pdf"
mv coursework.pdf "$coursework_project/coursework.pdf"
