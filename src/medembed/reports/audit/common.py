"""Shared parsing and document helpers for the coursework audit."""

import json
import re
import subprocess
from pathlib import Path

from ...paths import project_root

ROOT = project_root()
PAPER = ROOT / "reports" / "coursework" / "main.tex"
BUILD = PAPER.parent / "build"


def load_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def number(value, digits=4, signed=False):
    rendered = f"{abs(value):.{digits}f}".replace(".", ",")
    if value < 0:
        return f"−{rendered}"
    return f"+{rendered}" if signed else rendered


def require(needle, text, description):
    if needle not in text:
        raise ValueError(f"Coursework does not report {description}: {needle}")


def table_rows(text, header_fragment):
    lines = text.splitlines()
    start = next(
        (
            index
            for index, line in enumerate(lines)
            if header_fragment in line and line.lstrip().startswith("|")
        ),
        None,
    )
    if start is None:
        raise ValueError(f"Could not find Markdown table: {header_fragment}")
    rows = []
    for line in lines[start + 1 :]:
        if not line.lstrip().startswith("|"):
            if rows:
                break
            continue
        cells = [
            cell.strip().replace("**", "").replace("`", "")
            for cell in line.strip().strip("|").split("|")
        ]
        if all(re.fullmatch(r"[-: ]+", cell or " ") for cell in cells):
            continue
        rows.append(cells)
    return rows


def check_table_row(rows, key, expected, description):
    row = next((row for row in rows if row and row[0].startswith(key)), None)
    if row is None:
        raise ValueError(f"Missing row {key!r} in {description}")
    check_table_cells(row, expected, description, key)


def check_table_cells(row, expected, description, key):
    for column, value in expected.items():
        if column >= len(row) or row[column] != value:
            actual = row[column] if column < len(row) else "<missing>"
            raise ValueError(
                f"{description}, row {key!r}, column {column}: expected {value!r}, found {actual!r}"
            )


def check_local_link(target):
    if target.startswith(("http://", "https://", "#", "mailto:")):
        return
    relative = target.replace(r"\_", "_").replace(r"\#", "#").split("#", 1)[0]
    if relative and not (BUILD / relative).resolve().is_file():
        raise ValueError(f"Broken link from the coursework build directory: {target}")


def check_links(text):
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for target in pattern.findall(text):
        check_local_link(target)


def latex_table_to_markdown(block):
    """Render one Pandoc-style LaTeX longtable for the existing claim checks."""
    caption = re.search(
        r"\\caption(?:\[[^\]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}"
        r"(?:\\label\{[^}]+\})?\\\\",
        block,
        flags=re.DOTALL,
    )
    if caption is None:
        raise ValueError("Could not find a caption in a coursework longtable")
    body = block[caption.end() :]
    # Only the first heading belongs to the audit table. LaTeX repeats the
    # subsequent heading on later pages; it is not an experimental observation.
    body = re.sub(r"\\endfirsthead.*?\\endhead", "", body, flags=re.DOTALL)
    body = re.sub(r"\\endhead", "", body)
    body = body.replace(r"\end{longtable}", "")
    body = re.sub(r"\\begin\{minipage\}\[[^]]*\]\{[^}]*\}", "", body)
    body = body.replace(r"\end{minipage}", "")
    body = body.replace(r"\begin{tableheadcell}", "").replace(r"\end{tableheadcell}", "")
    body = re.sub(r"\\(?:toprule|midrule|bottomrule|endhead|endlastfoot)", "", body)
    body = re.sub(r"\\noalign\{[^}]*\}", "", body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    body = re.sub(r"\\(?:raggedleft|raggedright|centering|arraybackslash)", "", body)
    body = body.replace("{[}", "[").replace("{]}", "]")
    body = re.sub(r"\\(?:textbf|textit|texttt|emph|mathrm|mathbf)\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\\href\{[^}]*\}\{([^{}]*)\}", r"\1", body)
    body = body.replace(r"\textgreater{}", ">")
    body = body.replace(r"\textless{}", "<")
    body = body.replace("{[}", "[").replace("{]}", "]")
    body = body.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&")
    body = body.replace(r"\{[}", "[").replace(r"\{]}", "]")
    body = body.replace("{[}", "[").replace("{]}", "]")
    body = body.replace("{\\[}", "[").replace("{\\]}", "]")
    body = body.replace(r"\Delta", "Δ").replace(r"\times", "×")
    body = body.replace(r"\allowbreak", "").replace(r"\-", "")
    body = body.replace("$", "")

    rendered = []
    for raw_row in re.split(r"\\\\", body):
        raw_row = re.sub(r"\\(?:hline|cline\{[^}]*\})", "", raw_row)
        cells = [re.sub(r"\s+", " ", cell).strip() for cell in re.split(r"(?<!\\)\s*&\s*", raw_row)]
        cells = [cell for cell in cells if cell]
        if not cells:
            continue
        cells = [re.sub(r"\\([{}])", r"\1", cell) for cell in cells]
        rendered.append(cells)
    if len(rendered) < 2:
        raise ValueError("Could not parse the header and rows of a coursework longtable")
    width = max(map(len, rendered))
    rows = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in rendered]
    rows.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(rows)


def latex_audit_view(tex):
    """Convert LaTeX prose and tables to a transient Markdown audit view."""
    tables = []

    def replace_table(match):
        tables.append(latex_table_to_markdown(match.group(0)))
        return f"AUDITTABLEMARKER{len(tables):04d}"

    prose = re.sub(
        r"\\begin\{longtable\}.*?\\end\{longtable\}", replace_table, tex, flags=re.DOTALL
    )
    converted = subprocess.run(
        ["pandoc", "--from=latex", "--to=gfm", "--wrap=none"],
        input=prose,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    text = re.sub(
        r"^(#{1,5}) ", lambda match: "#" + match.group(1) + " ", converted, flags=re.MULTILINE
    )
    for index, table in enumerate(tables, 1):
        text = text.replace(f"AUDITTABLEMARKER{index:04d}", table)
    return text


def expanded_document(path):
    """Expand report and generated-result includes without omitting missing files."""
    raw = path.read_text(encoding="utf-8")

    def include(match):
        relative = Path(match.group(1))
        target = path.parent / relative
        if not target.exists():
            target = ROOT / relative
        if target.suffix != ".tex":
            target = target.with_suffix(".tex")
        if not target.resolve().is_relative_to(ROOT) or not target.is_file():
            raise ValueError(f"Missing or nonlocal LaTeX include: {target}")
        return expanded_document(target)

    return re.sub(r"\\input\{([^}]+)\}", include, raw)
