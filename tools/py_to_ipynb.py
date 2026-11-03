"""Convert a '# %%'-cell Python script into a Jupyter notebook (no outputs).

Usage: python tools/py_to_ipynb.py notebooks/amlf_pipeline.py notebooks/AMLF_ransomware_LLM_XAI.ipynb [--stop-before "## 10."]
"""
import sys
import nbformat


def split_cells(source):
    cells, kind, lines = [], None, []
    for line in source.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, lines))
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
            continue
        lines.append(line)
    if kind is not None:
        cells.append((kind, lines))
    out = []
    for kind, lines in cells:
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines)
            out.append(nbformat.v4.new_markdown_cell(text))
        else:
            out.append(nbformat.v4.new_code_cell("\n".join(lines)))
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    stop = sys.argv[sys.argv.index("--stop-before") + 1] if "--stop-before" in sys.argv else None
    cells = split_cells(open(src, encoding="utf-8").read())
    if stop:
        idx = next(i for i, c in enumerate(cells) if c.cell_type == "markdown" and c.source.startswith(stop))
        cells = cells[:idx]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    nbformat.write(nb, dst)
    print(f"wrote {dst} with {len(cells)} cells")


if __name__ == "__main__":
    main()
