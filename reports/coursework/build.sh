#!/usr/bin/env bash
set -euo pipefail

report_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$report_dir/../.." && pwd)
build_dir="$report_dir/build"
mkdir -p "$build_dir"

coursework_python=python3
if [[ -x "$repo_root/.venv/bin/python" ]]; then
  coursework_python="$repo_root/.venv/bin/python"
fi
run_medembed() {
  PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$coursework_python" -m medembed "$@"
}

run_medembed report finetuning
run_medembed report figures

coursework_build=$(mktemp -d "$build_dir/work.XXXXXX")
trap 'rm -rf "$coursework_build"' EXIT
cp "$report_dir"/*.tex "$coursework_build/"
cp -R "$report_dir/chapters" "$report_dir/appendices" "$coursework_build/"
ln -s "$repo_root/runs" "$coursework_build/runs"
export TEXINPUTS="$coursework_build:$coursework_build/chapters:$repo_root:${TEXINPUTS:-}"
cd "$coursework_build"

for coursework_pass in 1 2 3 4; do
  xelatex -interaction=nonstopmode -halt-on-error supplement.tex
  xelatex -interaction=nonstopmode -halt-on-error main.tex
done

"$coursework_python" - <<'PY'
from pathlib import Path
import re
import subprocess

info = subprocess.check_output(["pdfinfo", "main.pdf"], text=True)
pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
if pages > 60:
    raise SystemExit(f"Основной PDF содержит {pages} страниц; предел — 60.")
for name in ["main", "supplement"]:
    log = Path(name + ".log").read_text()
    messages = re.findall(
        r"^.*(?:Overfull|undefined|LaTeX Warning|Package hyperref Warning|Package xr Warning).*$",
        log, re.M,
    )
    if messages:
        raise SystemExit(name + ": исправьте предупреждения перед публикацией:\n" + "\n".join(messages))
print(f"Ограничение объёма и журналы проверены: {pages} страниц.")
PY

for coursework_document in main supplement; do
  for suffix in aux log out toc; do
    [[ ! -f "$coursework_document.$suffix" ]] || cp "$coursework_document.$suffix" "$build_dir/"
  done
done
mv main.pdf "$build_dir/main.pdf.tmp"
mv supplement.pdf "$build_dir/supplement.pdf.tmp"
mv "$build_dir/main.pdf.tmp" "$build_dir/main.pdf"
mv "$build_dir/supplement.pdf.tmp" "$build_dir/supplement.pdf"
