"""Build docs/AMLF_code_explained_line_by_line.docx from the pipeline script and tools/code_explanations.py."""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from code_explanations import E  # noqa: E402
from code_lines import AUTO  # noqa: E402

SCRIPT = ROOT / "notebooks" / "amlf_pipeline.py"
OUT = ROOT / "docs" / "AMLF_code_explained_line_by_line.docx"

GLOSSARY = [
    ("Target leakage", "A feature that directly reveals the label (e.g. 'threats' in UGRansome). Keeping it gives unrealistically perfect scores, so it is removed."),
    ("Stratified split", "Train/validation/test split that keeps the same Benign/Ransomware ratio in every part."),
    ("Fit on train only", "Every learned transformation (skewness transform, scaler, bins, encoder, vocabulary) is learned from the training split and only applied to validation/test, to avoid information leaking from the test set."),
    ("Skewness / Yeo-Johnson", "Skewness measures asymmetry of a distribution. Yeo-Johnson is a power transform (generalisation of Box-Cox that allows zeros) that makes a distribution more symmetric."),
    ("Min-Max scaling", "x' = (x - min) / (max - min): puts every feature in the range [0, 1] so features are comparable."),
    ("Quantile binning", "Cuts a numeric feature at its quantiles so each bin holds roughly the same number of records; each bin becomes a word (very low ... very high)."),
    ("Numerical-to-text", "Each record becomes a sentence of feature phrases, e.g. 'read write pages high | read execute pages low'. This is the input of the LLMs."),
    ("Tokenizer / tokens", "Splits the sentence into sub-word tokens from the model's vocabulary and maps them to ids. Each id is then mapped to a learned embedding vector."),
    ("Segment embeddings (EA/EB)", "In BERT a second learned vector is added to every token to say whether it belongs to sentence A (memory) or sentence B (network)."),
    ("Positional embeddings", "A learned vector per position that tells the transformer the order of the tokens."),
    ("[CLS] token", "Special first token; its final vector summarises the whole input and feeds the classification head."),
    ("Attention weights", "For each token, how much it looks at every other token when building its representation. We read the [CLS] row of the last layer."),
    ("Fine-tuning", "Continuing to train a pre-trained model (BERT, RoBERTa, DeBERTa) on our labelled data with a small learning rate."),
    ("Weighted loss", "Cross-entropy where each record is multiplied by a weight, so rare groups (PM benign) count as much as common ones."),
    ("Mixed precision (AMP)", "Uses 16-bit numbers on the GPU where safe; faster and uses less memory."),
    ("Macro-F1", "Average of the F1 scores of both classes; does not let the majority class hide poor minority-class performance."),
    ("ROC-AUC", "Probability that a random ransomware record gets a higher score than a random benign record (1 = perfect, 0.5 = random)."),
    ("SHAP (Kernel SHAP)", "Game-theory method: a feature's Shapley value is its average contribution to the prediction over all combinations of other features."),
    ("LIME", "Explains one prediction by perturbing the input around it and fitting a simple local linear model."),
    ("Fidelity (deletion test)", "If an explanation is faithful, replacing the features it ranks highest should change the prediction most."),
    ("Stability", "Rank correlation of two explanation runs with different random seeds (1 = identical)."),
    ("AutoEncoder", "Neural network trained to reconstruct its input through a small bottleneck; the bottleneck (code) is a compressed feature set."),
]


def shade(cell, hex_colour):
    props = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_colour)
    props.append(shd)


def sections(path):
    """Yield (title, description, lines) for every code cell, keeping the preceding markdown."""
    title, desc, kind, buf = "Setup", [], None, []
    out = []
    for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.startswith("# %%"):
            if kind == "code":
                out.append((title, " ".join(desc).strip(), buf))
                desc = []
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
            if kind == "markdown":
                desc = []
            continue
        if kind == "markdown":
            m = re.match(r"#\s*(#+)\s*(.*)", line)
            if m:
                title = m.group(2).strip()
            elif line.startswith("# "):
                desc.append(line[2:])
            continue
        if line.strip():
            buf.append((no, line))
    if kind == "code":
        out.append((title, " ".join(desc).strip(), buf))
    return out


def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(1.6)
        s.top_margin = s.bottom_margin = Cm(1.6)

    doc.add_heading("AMLF Ransomware Detection – Code Explained Line by Line", 0)
    doc.add_paragraph(
        "This document walks through every line of notebooks/amlf_pipeline.py (the same code as the notebook "
        "AMLF_ransomware_LLM_XAI.ipynb). The code is grouped by notebook section. For each section the purpose is "
        "given first, followed by a table with the script line number, the code and a plain-English explanation. "
        "Comment lines and docstrings are shown in grey: they are not executed and only document the code.")
    doc.add_paragraph(
        "Tip for explaining the code: for each section, first say WHAT it achieves (the purpose paragraph), then WHY "
        "(the design decision, e.g. avoiding leakage or class imbalance) and only then HOW (the individual lines).")

    doc.add_heading("Key concepts used in the code", 1)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Light Grid Accent 1"
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Concept", "Meaning"
    for term, meaning in GLOSSARY:
        row = table.add_row().cells
        row[0].text, row[1].text = term, meaning
    for row in table.rows:
        row.cells[0].width, row.cells[1].width = Cm(4.5), Cm(13.3)

    doc.add_heading("Pipeline at a glance", 1)
    for step in ["Install missing packages and configure paths, seeds and device.",
                 "Load and audit both datasets (types, missing values, duplicates).",
                 "Detect and remove target-leakage columns; remove duplicate and contradictory rows.",
                 "Stratified 70/15/15 train/validation/test split.",
                 "Exploratory plots (class balance, leakage, triangular correlation, category rates, box plots).",
                 "Skewness analysis, automatic choice of log/sqrt/Yeo-Johnson, Min-Max scaling.",
                 "Feature relevance with mutual information and Random Forest importance.",
                 "Numerical-to-text: zero-aware quantile binning into words; export of the preprocessed CSV.",
                 "Baselines: Logistic Regression, K-NN, Random Forest, TF-IDF, GRU (RNN), AutoEncoder features.",
                 "Dual-source fine-tuning of BERT, RoBERTa and DeBERTa with a group-balanced loss.",
                 "Loss curves, ROC curves, confusion matrices, attention analysis, embeddings before/after.",
                 "SHAP and LIME explanations with fidelity, stability, agreement and runtime.",
                 "Final comparison of all models."]:
        doc.add_paragraph(step, style="List Number")

    cells = sections(SCRIPT)
    for idx, (title, desc, lines) in enumerate(cells):
        expl = iter(E[idx])
        doc.add_page_break() if idx in (1, 9, 15) else None
        doc.add_heading(f"Cell {idx + 1}: {title}", 1)
        if desc:
            doc.add_paragraph(desc)
        tbl = doc.add_table(rows=1, cols=3)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = tbl.rows[0].cells
        for c, text in zip(hdr, ["Line", "Code", "Explanation"]):
            c.text = text
            c.paragraphs[0].runs[0].bold = True
            shade(c, "D9E2F3")
        for no, code in lines:
            auto = AUTO.match(code)
            if auto:
                stripped = code.strip()
                meaning = ("Comment (not executed): " + stripped.lstrip("# ")) if stripped.startswith("#") else \
                          ("Docstring (not executed) – summary of the function: " + stripped.strip('"'))
            else:
                meaning = next(expl)
            row = tbl.add_row().cells
            row[0].text = str(no)
            run = row[1].paragraphs[0].add_run(code.rstrip())
            run.font.name = "Consolas"
            run.font.size = Pt(7.5)
            row[2].text = meaning
            for p in row[2].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
            if auto:
                for c in row:
                    shade(c, "F2F2F2")
                    for p in c.paragraphs:
                        for r in p.runs:
                            r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
        assert next(expl, None) is None, f"unused explanations in cell {idx}"
        for row in tbl.rows:
            row.cells[0].width, row.cells[1].width, row.cells[2].width = Cm(1.1), Cm(8.6), Cm(8.1)

    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
