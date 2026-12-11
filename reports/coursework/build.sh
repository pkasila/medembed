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
mkdir -p "$coursework_build/runs/encoder-finetuning"
cp "$repo_root/runs/encoder-finetuning/"*.tex "$coursework_build/runs/encoder-finetuning/"
ln -s "$repo_root/runs/coursework-figures" "$coursework_build/runs/coursework-figures"
"$coursework_python" - "$coursework_build" <<'PY'
import re
import sys
from pathlib import Path

directory = Path(sys.argv[1])
connectives = (
    "а и но да или либо ни не в во к ко на над о об обо от ото по под про с со "
    "у за до из изо из-за из-под без безо для при через сквозь перед пред между около возле "
    "вопреки благодаря согласно помимо кроме среди вследствие после против "
    "ради вдоль вокруг ввиду вместо относительно если что чтобы хотя когда "
    "пока поскольку лишь как чем вне насчёт вроде сверх спустя вплоть несмотря "
    "посредством наряду нежели будто словно "
    "і ў у з са да ад аб на над пад пра без для пры праз перад паміж "
    "пасля каля або ці але што каб калі пакуль бо чым ня ані затое аднак "
    "a an the and or nor but for of to in on at by with without from into "
    "onto across as over under within between during through after before "
    "than if while because although against among upon off per via since unless yet so"
).split()
protected = re.compile(r"(\\\([^\n]*?\\\)|(?<!\\)\$[^$\n]*(?<!\\)\$|\\(?:nolinkurl|url)\{[^{}]*\})")
join_next = re.compile(
    r"(?<![\w./:@\\-])(?:" + "|".join(dict.fromkeys(connectives)) +
    r") +(?=[^\s&%~]|$)(?!\\\\)",
    flags=re.IGNORECASE,
)
digit_groups = re.compile(
    r"(?<![\w.,/])\d{1,3}(?:[ ~\u00a0\u202f]+\d{3})+(?!\d)"
)
group_space = re.compile(r"[ ~\u00a0\u202f]+")
count_words = (
    r"групп\w*|пациент\w*|сним(?:ок|к\w*)|изображен\w*|мет(?:ок|к\w*)|"
    r"эпох\w*|шаг\w*|обновлен\w*|повтор\w*|предъявлен\w*|"
    r"прогон\w*|запуск\w*|раз(?:а|ов)?|наблюден\w*|блок\w*|"
    r"токен\w*|параметр\w*|проход\w*|сравнен\w*|контраст\w*|"
    r"итерац\w*|яче(?:ек|й\w+)|сочетан\w*|значен\w*|вектор\w*|"
    r"пиксел\w*|категор\w*|класс\w*|выборок|выборк\w*|разбиен\w*|"
    r"строк\w*|страниц\w*|рисун(?:ок|к\w*)|источник\w*|таблиц\w*|"
    r"модел\w*|способ\w*|вариант\w*|компонент\w*|файл\w*|"
    r"запис(?:ь|ей|[ия]\w*)|индекс\w*|пар(?:а|ы|ах|ам|ами)?|"
    r"пример\w*|фрагмент\w*|оцен(?:ок|к\w*)|ДИ|интервал\w*|"
    r"МиБ|ГиБ|МБ|ГБ|мин|ч|vCPU|MiB|GiB|MB|GB|"
    r"пацыент\w*|здым(?:ак|к\w*)|паўтор\w*|старонак|старонк\w*|"
    r"малюн\w*|крыніц\w*|ітэрацы\w*|"
    r"patients?|images?|radiographs?|repeats?|pages?|figures?|references?|"
    r"epochs?|steps?|updates?|minutes?|seconds?|hours?|CI"
)
count_modifier = (
    r"обучающ\w*|уникальн\w*|размеченн\w*|фронтальн\w*|"
    r"дополнительн\w*|положительн\w*|отрицательн\w*|нов\w*|"
    r"визуальн\w*|тестов\w*|допустим\w*|главн\w*|непересекающ\w*|"
    r"повторн\w*|экспертн\w*|прежн\w*"
)
number_with_word = re.compile(
    r"(?<![\w.,])(\d+(?:\\,\d{3})*(?:[.,]\d+)?(?:\\%|-(?:м|й|я|е|го|му|х|ми))?)"
    r"[ \t]+((?:(?:" + count_modifier + r")[ \t]+){0,2}(?:" + count_words + r"))(?![\w-])",
    flags=re.IGNORECASE,
)
sources = [
    directory / "frontmatter.tex",
    directory / "conclusion.tex",
    directory / "references.tex",
    *(directory / "chapters").glob("*.tex"),
    *(directory / "appendices").glob("*.tex"),
    *(directory / "runs/encoder-finetuning").glob("*.tex"),
]
for path in sources:
    source = protected.split(path.read_text())
    for index in range(0, len(source), 2):
        prose = digit_groups.sub(
            lambda match: group_space.sub(lambda _: r"\,", match[0]), source[index]
        )
        prose = number_with_word.sub(
            lambda match: match[1] + "~" + "~".join(match[2].split()), prose
        )
        source[index] = join_next.sub(lambda m: m[0].rstrip(" ") + "~", prose)
    path.write_text("".join(source))
PY
export TEXINPUTS="$coursework_build:$coursework_build/chapters:$repo_root:${TEXINPUTS:-}"
cd "$coursework_build"

for coursework_pass in 1 2 3 4; do
  xelatex -interaction=nonstopmode -halt-on-error main.tex
done

"$coursework_python" - <<'PY'
from pathlib import Path
import re
import subprocess

info = subprocess.check_output(["pdfinfo", "main.pdf"], text=True)
pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
log = Path("main.log").read_text()
boundary = re.search(r"^Coursework main pages: (\d+)$", log, re.M)
if not boundary or not 0 < int(boundary[1]) < pages:
    raise SystemExit("Не удалось определить число страниц до конца заключения.")
main_pages = int(boundary[1])
if main_pages > 60:
    raise SystemExit(f"До конца заключения {main_pages} страниц при лимите 60.")
messages = re.findall(r"^.*(?:Overfull|undefined|LaTeX Warning|Package hyperref Warning).*$", log, re.M)
if messages:
    raise SystemExit("Исправьте предупреждения перед публикацией:\n" + "\n".join(messages))
print(f"До конца заключения {main_pages} страниц при лимите 60. Всего в PDF {pages} страниц.")
PY

mv main.pdf "$build_dir/main.pdf.tmp"
mv "$build_dir/main.pdf.tmp" "$build_dir/main.pdf"
rm -f "$build_dir"/supplement.{pdf,aux,log,out,toc}
