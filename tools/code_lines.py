"""Shared helper: split the pipeline script into code cells and the lines that need an explanation."""
import re

AUTO = re.compile(r'^\s*(#.*|"""[^"]*"""\s*)$')


def code_cells(path):
    """Return a list of (title, [(line_no, text, needs_explanation)]) for every code cell."""
    cells, title, current, kind = [], "Setup", None, None
    for no, line in enumerate(open(path, encoding="utf-8").read().splitlines(), start=1):
        if line.startswith("# %%"):
            if kind == "code" and current:
                cells.append((title, current))
            kind = "markdown" if "[markdown]" in line else "code"
            current = []
            continue
        if kind == "markdown":
            m = re.match(r"#\s*#+\s*(.*)", line)
            if m and not current:
                title = m.group(1).strip()
                current = ["title-set"]
            continue
        if line.strip():
            current.append((no, line, not AUTO.match(line)))
    if kind == "code" and current:
        cells.append((title, current))
    return [(t, [x for x in c if isinstance(x, tuple)]) for t, c in cells]
