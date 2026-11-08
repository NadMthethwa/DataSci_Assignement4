"""Build the report draft docs/AMLF_Report_Draft.docx from the tables and figures in outputs/.

The structure follows the 'Suggested Report Structure' of the assignment brief section by section, and every
number is read from outputs/tables, so the text always matches the notebook run. Figure and table numbers are
resolved automatically (the document is built twice: the first pass collects the numbers).

Usage:  python tools/build_report.py            (then: python tools/docx_to_pdf.py docs/AMLF_Report_Draft.docx docs/AMLF_Report_Draft.pdf)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "docs" / "AMLF_Report_Draft.docx"

STUDENT = "Ndumiso Mthethwa"
INSTRUCTOR = "Dr. Mike Nkongolo Wa Nkongolo"
LLM_NAMES = ["BERT (fine-tuned)", "RoBERTa (fine-tuned)", "DeBERTa (fine-tuned)"]


# --------------------------------------------------------------------------- helpers
def field(paragraph, instr, placeholder_text):
    """Insert a Word field (TOC, SEQ ...). Word fills it when fields are updated (F9)."""
    run = paragraph.add_run()
    for kind, text in [("begin", None), ("instr", instr), ("separate", None)]:
        if kind == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        run._r.append(el)
    placeholder = paragraph.add_run(placeholder_text)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    paragraph.add_run()._r.append(end)
    return placeholder


def shade(cell, hex_colour):
    props = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_colour)
    props.append(shd)


class Report:
    def __init__(self, refs):
        self.doc = Document()
        self.refs, self.found = refs, {}
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.line_spacing = 1.05
        for name, size in [("Heading 1", 14), ("Heading 2", 12)]:
            self.doc.styles[name].font.size = Pt(size)
            self.doc.styles[name].paragraph_format.space_before = Pt(10)
            self.doc.styles[name].paragraph_format.space_after = Pt(4)
        cap = self.doc.styles["Caption"]
        cap.font.size, cap.font.italic = Pt(9), False
        cap.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        cap.paragraph_format.space_after = Pt(1)
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Cm(2.0)
            s.top_margin = s.bottom_margin = Cm(1.8)
        self.fig_no = self.tab_no = 0

    # references -----------------------------------------------------------
    def F(self, key):
        return f"Figure {self.refs.get(('Figure', key), '?')}"

    def T(self, key):
        return f"Table {self.refs.get(('Table', key), '?')}"

    # text -----------------------------------------------------------------
    def h(self, text, level=1):
        self.doc.add_heading(text, level)

    def p(self, text, lead=None, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        para = self.doc.add_paragraph()
        para.alignment = align
        if lead:
            para.add_run(lead).bold = True
        run = para.add_run(text)
        run.italic = italic
        if size:
            run.font.size = Pt(size)
        return para

    def bullets(self, items, style="List Bullet"):
        for item in items:
            para = self.doc.add_paragraph(style=style)
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            para.paragraph_format.space_after = Pt(2)
            if isinstance(item, tuple):
                para.add_run(item[0]).bold = True
                para.add_run(item[1])
            else:
                para.add_run(item)

    def front_heading(self, text):
        para = self.doc.add_paragraph()
        run = para.add_run(text)
        run.bold, run.font.size = True, Pt(14)
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

    # captions, figures, tables ---------------------------------------------
    def caption(self, kind, key, title, note=None):
        para = self.doc.add_paragraph(style="Caption")
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER if kind == "Figure" else WD_ALIGN_PARAGRAPH.LEFT
        para.add_run(f"{kind} ").bold = True
        if kind == "Figure":
            self.fig_no += 1
            number = self.fig_no
        else:
            self.tab_no += 1
            number = self.tab_no
        num = field(para, f"SEQ {kind} \\* ARABIC", str(number))
        num.bold = True
        para.add_run(f". {title}")
        self.found[(kind, key)] = number
        if note:  # explanation of what the plot reveals (kept out of the list of figures)
            n = self.doc.add_paragraph()
            n.alignment = WD_ALIGN_PARAGRAPH.CENTER if kind == "Figure" else WD_ALIGN_PARAGRAPH.LEFT
            r = n.add_run(note)
            r.italic, r.font.size = True, Pt(8.5)
            r.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
            n.paragraph_format.space_after = Pt(6)

    def figure(self, key, title, note, width=15.0):
        path = FIG / f"{key}.png"
        if path.exists():
            self.doc.add_picture(str(path), width=Cm(width))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self.doc.paragraphs[-1].paragraph_format.space_after = Pt(0)
            self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        else:
            self.p(f"[missing figure {key}.png – run the notebook]")
        self.caption("Figure", key, title, note)

    def table(self, key, df, title, widths=None, font=8.0, header_fill="1F3A5F"):
        self.caption("Table", key, title)
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for c, col in zip(t.rows[0].cells, df.columns):
            c.text = str(col)
            shade(c, header_fill)
            for r in c.paragraphs[0].runs:
                r.bold = True
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for i, (_, row) in enumerate(df.iterrows()):
            cells = t.add_row().cells
            for c, v in zip(cells, row.values):
                c.text = f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
                if i % 2:
                    shade(c, "EEF3F8")
        if widths:
            for j, col in enumerate(t.columns):
                col.width = Cm(widths[j])
        for row in t.rows:
            for j, c in enumerate(row.cells):
                if widths:
                    c.width = Cm(widths[j])
                for para in c.paragraphs:
                    para.paragraph_format.space_after = Pt(0)
                    for r in para.runs:
                        r.font.size = Pt(font)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(2)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def read(name):
    path = TAB / name
    return pd.read_csv(path) if path.exists() else None


# --------------------------------------------------------------------------- generated figures
def framework_figure():
    """Draw the AMLF overview diagram (report-structure graph)."""
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.axis("off")
    boxes = [
        (0.02, 0.62, "UGRansome\n(network traffic,\nexternal C2 behaviour)", "#d8e6f0"),
        (0.02, 0.18, "Process Memory\n(memory privileges,\ninternal traces)", "#d8e6f0"),
        (0.19, 0.40, "§2.1 Audit & cleaning\nleakage removal,\nde-duplication", "#e9f0e1"),
        (0.35, 0.40, "§2.3–2.4 Statistics,\nskewness fix, Min-Max\nscaling, relevance", "#e9f0e1"),
        (0.51, 0.40, "§2.5 Numerical-to-text\nquantile binning →\nfeature phrases", "#e9f0e1"),
        (0.67, 0.62, "§3 Dual-source LLMs\nBERT / RoBERTa / DeBERTa\n[CLS] A=memory [SEP] B=network", "#fde2cf"),
        (0.67, 0.18, "§3 Baselines\nLR, K-NN, RF, TF-IDF, GRU,\nDQN (RL), AutoEncoder", "#fde2cf"),
        (0.84, 0.62, "§3.2 Evaluation\nF1, ROC-AUC, loss, time,\nattention, embeddings", "#f4e3f0"),
        (0.84, 0.18, "§2.2–2.3 XAI\nSHAP & LIME, fidelity,\nXAI-guided enhancement", "#f4e3f0"),
    ]
    for x, y, text, colour in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.145, 0.24, facecolor=colour, edgecolor="#333", lw=1.2))
        ax.text(x + 0.0725, y + 0.12, text, ha="center", va="center", fontsize=9.5)
    arrows = [((0.165, 0.74), (0.19, 0.56)), ((0.165, 0.30), (0.19, 0.46)), ((0.335, 0.52), (0.35, 0.52)),
              ((0.495, 0.52), (0.51, 0.52)), ((0.655, 0.56), (0.67, 0.70)), ((0.655, 0.46), (0.67, 0.30)),
              ((0.815, 0.74), (0.84, 0.74)), ((0.815, 0.30), (0.84, 0.30)), ((0.9125, 0.62), (0.9125, 0.42))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
    ax.text(0.5, 0.03, "§4 Conclusion: answers to the research questions, recommendations for the NCF, limitations",
            ha="center", fontsize=10.5, style="italic")
    ax.set_title("Advanced Machine Learning Framework (AMLF): structure of the work and of this report", fontsize=12)
    plt.savefig(FIG / "00_framework_overview.png", dpi=200, bbox_inches="tight")
    plt.close()


def cover_figure():
    """Cover illustration: a record as tokens -> transformer -> prediction explained by SHAP."""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    fig.patch.set_facecolor("#0f2238")
    ax.set_facecolor("#0f2238")
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    tokens = [("[CLS]", "#556b85"), ("read write execute pages high", "#e76f51"), ("read pages low", "#2a9d8f"),
              ("[SEP]", "#556b85"), ("flag r", "#e76f51"), ("address 1dicetjb", "#e76f51"), ("port 5066", "#7c8ca0"),
              ("[SEP]", "#556b85")]
    y = 4.0
    x = 0.2
    for text, colour in tokens:
        w = 0.14 * len(text) + 0.35
        if x + w > 11.8:
            x, y = 0.2, y - 0.62
        ax.add_patch(plt.Rectangle((x, y - 0.22), w, 0.46, facecolor=colour, edgecolor="white", lw=0.8))
        ax.text(x + w / 2, y, text, color="white", ha="center", va="center", fontsize=10, family="monospace")
        x += w + 0.12
    ax.text(0.2, 2.75, "E_A memory  +  E_B network  +  positional P_i", color="#c9d6e3", fontsize=10, style="italic")
    ax.add_patch(plt.Rectangle((0.2, 1.0), 3.9, 1.4, facecolor="#1f3a5f", edgecolor="#9fc5e8", lw=1.5))
    ax.text(2.15, 1.95, "BERT · RoBERTa · DeBERTa", color="white", ha="center", fontsize=13, weight="bold")
    ax.text(2.15, 1.4, "self-attention over feature phrases", color="#c9d6e3", ha="center", fontsize=10)
    ax.annotate("", xy=(5.0, 1.7), xytext=(4.2, 1.7), arrowprops=dict(arrowstyle="-|>", lw=2.2, color="white"))
    ax.text(5.15, 1.95, "Ransomware", color="#ffb4a2", fontsize=15, weight="bold")
    ax.text(5.15, 1.35, "p = 0.97", color="white", fontsize=13)
    bars = [("read write execute pages high", 0.42), ("flag r", 0.27), ("address 1dicetjb", 0.18), ("read pages low", -0.12)]
    for k, (name, value) in enumerate(bars):
        yy = 2.25 - k * 0.45
        ax.add_patch(plt.Rectangle((10.4, yy - 0.15), value * 3.5, 0.3, facecolor="#e76f51" if value > 0 else "#2a9d8f"))
        ax.text(9.85, yy, name, color="white", ha="right", va="center", fontsize=8.5)
    ax.text(10.4, 2.65, "SHAP / LIME evidence", color="#c9d6e3", fontsize=10, style="italic", ha="center")
    ax.plot([10.4, 10.4], [0.6, 2.45], color="white", lw=0.8)
    plt.savefig(FIG / "00_cover.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


# --------------------------------------------------------------------------- content
def build(refs):
    audit = read("01_raw_audit.csv")
    leak = read("02_leakage_check.csv")
    feats = read("03_feature_categorisation.csv")
    splits = read("04_split_sizes.csv")
    skew = read("05_skewness_transforms.csv")
    rel = read("06_feature_relevance.csv")
    edges = read("07_bin_edges.csv")
    examples = read("08_numeric_to_text_examples.csv")
    results = read("12_all_results.csv")
    llm_info = read("10_llm_training_summary.csv")
    hist = read("11_llm_epoch_history.csv")
    att = read("13_feature_attention.csv")
    sil = read("14_embedding_silhouette.csv")
    emb_ex = read("15_embedding_example.csv")
    xg = read("16_xai_global_importance.csv")
    xq = read("17_xai_quality.csv")
    rs = read("19_run_settings.csv").iloc[0]
    enh = read("20_xai_enhancement.csv")

    def res(model, ds, col="f1_macro"):
        return results[(results["model"] == model) & (results["dataset"] == ds)][col].iloc[0]

    def top(df, ds, col, n=3, src="source"):
        return df[df[src] == ds].groupby("feature")[col].mean().sort_values(ascending=False).index[:n].tolist()

    base = results[results["family"] != "LLM"]
    llm = results[results["family"] == "LLM"]
    best_base = {d: base[base["dataset"] == d].sort_values("f1_macro", ascending=False).iloc[0] for d in ["UGRansome", "PM"]}
    best_llm = {d: llm[llm["dataset"] == d].sort_values("f1_macro", ascending=False).iloc[0] for d in ["UGRansome", "PM"]}
    rf_u = rel[rel["dataset"] == "UGRansome"].sort_values("rf_importance", ascending=False)["feature"].tolist()
    rf_p = rel[rel["dataset"] == "PM"].sort_values("rf_importance", ascending=False)["feature"].tolist()
    mi_u = rel[rel["dataset"] == "UGRansome"].sort_values("mutual_information", ascending=False)["feature"].tolist()
    shap_u, shap_p = top(xg, "UGRansome", "shap"), top(xg, "PM", "shap")
    lime_u, lime_p = top(xg, "UGRansome", "lime"), top(xg, "PM", "lime")
    att_u, att_p = top(att, "UGRansome", "attention"), top(att, "PM", "attention")
    q = xq.groupby("method")[["fidelity_top1", "fidelity_top3", "stability_spearman", "seconds_per_instance"]].mean()
    q_src = xq.groupby(["source", "method"])["fidelity_top1"].mean().unstack()
    agree = xq[xq["method"] == "SHAP"]["agreement_with_LIME"].mean()
    agree_att = xq[xq["method"] == "SHAP"]["agreement_with_attention"].mean()
    rob_pm = xq[(xq["model"] == "RoBERTa") & (xq["source"] == "PM")].set_index("method")
    silp = sil.pivot(index="model", columns="stage", values="silhouette_by_label")
    mins = llm_info.set_index("model")["train_time_s"] / 60
    sp = splits.set_index(["dataset", "split"])
    n_ugr, n_pm = int(sp.loc["UGRansome"]["rows"].sum()), int(sp.loc["PM"]["rows"].sum())
    n_train = int(sp.xs("train", level="split")["rows"].sum())
    epochs = int(rs["epochs"])

    # enhancement summary
    e = enh.copy()
    kept_n = e[e["input"] == "SHAP-selected features"].groupby("source")["features"].first()
    all_n = e[e["input"] == "all features"].groupby("source")["features"].first()
    piv_f1 = e.pivot_table(index=["source", "model"], columns="input", values="f1_macro")
    piv_tok = e.dropna(subset=["mean_tokens"]).pivot_table(index=["source", "model"], columns="input", values="mean_tokens")
    piv_time = e.dropna(subset=["infer_time_s"]).pivot_table(index=["source", "model"], columns="input", values="infer_time_s")
    tok_cut = {s: 1 - piv_tok.loc[s]["SHAP-selected features"].mean() / piv_tok.loc[s]["all features"].mean() for s in ["UGRansome", "PM"]}
    time_cut = {s: 1 - piv_time.loc[s]["SHAP-selected features"].sum() / piv_time.loc[s]["all features"].sum() for s in ["UGRansome", "PM"]}
    llm_rows = [m for m in piv_f1.index.get_level_values(1).unique() if not m.startswith("Random")]
    f1_change = {s: (piv_f1.loc[s].loc[llm_rows]["SHAP-selected features"] - piv_f1.loc[s].loc[llm_rows]["all features"]) for s in ["UGRansome", "PM"]}
    rf_change = {s: piv_f1.loc[(s, "Random Forest (phrase codes)"), "SHAP-selected features"] - piv_f1.loc[(s, "Random Forest (phrase codes)"), "all features"] for s in ["UGRansome", "PM"]}

    R = Report(refs)
    d = R.doc

    # ======================================================================= cover
    band = d.add_paragraph()
    band.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = band.add_run("UNIVERSITY OF PRETORIA  ·  DEPARTMENT OF INFORMATICS")
    r.bold, r.font.size = True, Pt(11)
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    d.add_paragraph()
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Explaining the Ransomware Detector")
    r.bold, r.font.size = True, Pt(28)
    r.font.color.rgb = RGBColor(0x0F, 0x22, 0x38)
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Ransomware Detection Using LLM and XAI Techniques: an Advanced Machine Learning Framework that "
                  "combines BERT, RoBERTa and DeBERTa with SHAP and LIME on network-traffic and process-memory data")
    r.font.size, r.italic = Pt(13), True
    d.add_picture(str(FIG / "00_cover.png"), width=Cm(16.5))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.add_paragraph()
    for label, value in [("Assignment", "Assignment 4 (individual)"), ("Student", STUDENT),
                         ("Student number", "[your student number]"), ("Course", "[course code and name]"),
                         ("Instructor", INSTRUCTOR), ("Prepared for", "Norwegian Cybersecurity Firm (NCF), ATI-MD division"),
                         ("Submission date", "[submission date]")]:
        para = d.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = Pt(2)
        a = para.add_run(f"{label}: ")
        a.bold, a.font.size = True, Pt(12)
        para.add_run(value).font.size = Pt(12)
    R.page_break()

    # ======================================================================= front matter
    R.front_heading("Table of Contents")
    field(d.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Press Ctrl+A, then F9, to build the table of contents.")
    R.front_heading("List of Figures")
    field(d.add_paragraph(), 'TOC \\h \\z \\c "Figure"', "Press F9 to build the list of figures.")
    R.front_heading("List of Tables")
    field(d.add_paragraph(), 'TOC \\h \\z \\c "Table"', "Press F9 to build the list of tables.")
    R.page_break()

    # ======================================================================= 1 introduction
    R.h("1. Introduction")
    R.h("1.1 Overview of the datasets and the goal", 2)
    R.p("Ransomware is becoming more evasive and adaptive, and security analysts and regulators now expect detection "
        "systems to justify their decisions as well as to be accurate. This report designs an Advanced Machine Learning "
        "Framework (AMLF) for a Norwegian cybersecurity firm (NCF) that combines transformer-based large language models "
        "(LLMs) – BERT (Devlin et al., 2019), RoBERTa (Liu et al., 2019) and DeBERTa (He et al., 2021; He, Gao and Chen, "
        "2023) – with the post-hoc explanation methods SHAP (Lundberg and Lee, 2017) and LIME (Ribeiro, Singh and "
        "Guestrin, 2016) to classify records as Benign or Ransomware.")
    ua = audit[audit.iloc[:, 0] == "UGRansome"]
    R.p(f"Two complementary datasets are used. UGRansome (Nkongolo, van Deventer and Kasongo, 2021) contains 10,000 "
        f"network-flow records with {len(ua) - 1} attributes (protocol, TCP flag, ransomware family, Bitcoin addresses, "
        f"BTC/USD amounts, NetFlow bytes, cluster, port and time) and describes command-and-control behaviour outside the "
        f"host. The Process Memory (PM) dataset (Singh, Ikuesan and Venter, 2022) contains 10,186 records that count the "
        f"memory regions of a running process by access privilege – read (r), read-write (rw), read-execute (rx), "
        f"read-write-copy (rwc), read-write-execute (rwx) and read-write-execute-copy (rwxc) – collected in a Cuckoo "
        f"sandbox, and describes behaviour inside the host. The goal is a binary classifier that is accurate on both "
        f"sources and whose every decision can be explained at feature level.")
    R.h("1.2 Purpose of the assignment and research questions", 2)
    R.p("The purpose is to demonstrate a complete, reproducible pipeline: data preparation, numerical-to-text "
        "transformation, fine-tuning of three transformers, evaluation against classical, recurrent and "
        "reinforcement-learning baselines, and explainability whose quality is measured rather than assumed. The "
        "primary research question is: how can XAI and LLMs be integrated to improve the interpretability of "
        "ransomware classification? It is broken down into five sub-questions:")
    R.bullets(["RQ1 – Which UGRansome and PM features are crucial for ransomware classification?",
               "RQ2 – How do LIME and SHAP improve the interpretability of the classification models?",
               "RQ3 – How does the LLM-XAI framework perform compared with traditional methods (K-NN, RL and RNN)?",
               "RQ4 – What are the limitations of LIME versus SHAP when explaining BERT, RoBERTa and DeBERTa?",
               "RQ5 – To what extent does a feature-extraction algorithm (AutoEncoder) enhance interpretability and precision?"])
    R.h("1.3 Framework design and rationale", 2)
    R.p("The framework is built around one idea: if the model reads the evidence as words, its decisions can be "
        "explained in words. Each design decision, and the reason for it, is listed in " + R.T("design") + ".")
    design = pd.DataFrame([
        ("Remove label-revealing columns", "UGRansome 'threats' and PM 'category'/'family' define the label; keeping them gives a meaningless 100% score."),
        ("Zero-aware quantile binning into level words", "Pre-trained vocabularies already contain 'low', 'high' and 'zero'; the ordinal words are readable by analysts and by the models."),
        ("One phrase per feature ('read write execute pages high')", "Gives SHAP and LIME interpretable units that map back to one original feature."),
        ("Dual-source sentence pairs (A = memory, B = network)", "Implements the E_A / E_B segment design of the brief; one model learns from both sources."),
        ("Three transformers (BERT, RoBERTa, DeBERTa)", "Compares segment embeddings, more robust pre-training and disentangled relative-position attention."),
        ("Group-balanced weighted loss", "PM is 85% ransomware; every (source, class) group contributes equally, so the rare PM-benign class is learned."),
        ("Baselines incl. K-NN, GRU (RNN), DQN (RL), AutoEncoder", "Answers RQ3 and RQ5 on exactly the same splits."),
        ("SHAP + LIME + attention, with fidelity/stability tests", "An explanation is trusted only if removing the features it names changes the prediction."),
        ("XAI-guided input pruning", "Uses the explanations to make the model cheaper (mission 2: model enhancement)."),
    ], columns=["Design decision", "Rationale"])
    R.table("design", design, "Framework design decisions and their rationale.", widths=[5.4, 11.6], font=8)
    R.h("1.4 Structure of the report", 2)
    R.p(R.F("00_framework_overview") + " shows the framework and maps every stage to a section. Section 2 reports "
        "data preparation together with the embedding, attention, SHAP and LIME analyses requested in Sections 2.2–2.3 "
        "of the brief; Section 3 covers model choice, training, evaluation and interpretation; Section 4 answers the "
        "research questions and gives recommendations for the NCF.")
    R.figure("00_framework_overview", "Structure of the AMLF framework and of this report",
             "Two data sources flow through cleaning, normalisation and numerical-to-text encoding into the dual-source "
             "LLMs and baselines; evaluation and XAI close the loop.", width=15.5)

    # ======================================================================= 2 data preparation
    R.h("2. Data Preparation")
    R.h("2.1 Data cleaning", 2)
    R.p("UGRansome has no missing values. In PM, 'family' is missing for 1,364 records (all benign applications); no "
        "imputation was needed because the column was removed for a more serious reason (target leakage). Data types "
        "were consistent, and text values were trimmed of surrounding whitespace.", lead="Missing and unknown values. ")
    R.p("A label-purity check measured, for every candidate column, the average share of the majority class within "
        "each of its values (" + R.T("leak") + "). UGRansome 'threats' has purity 1.00: Blacklist, Botnet, DoS, "
        "NerisBotnet and Spam are always Ransomware, while Scan, Port Scanning, SSH and UDP Scan are always Benign ("
        + R.F("02_leakage_columns") + "). PM 'category' and 'family' also have purity 1.00. Such columns encode the "
        "label definition itself; a model using them scores close to 100% but learns nothing transferable – a classic "
        "case of target leakage (Kaufman et al., 2012). They were excluded.", lead="Inconsistencies and target leakage. ")
    R.table("leak", leak.assign(mean_label_purity=leak["mean_label_purity"].round(3)),
            "Label purity of candidate columns (1.0 = the column reveals the label).", widths=[3, 3, 4], font=8.5)
    R.p(f"PM contained 6,221 exact duplicate rows; after removing the leakage columns only the six privilege counts "
        f"remain and many records become identical. Keeping them would put copies of one record in both the training "
        f"and test sets and inflate scores, so duplicates were removed (10,186 → 1,883), and 11 feature vectors that "
        f"occur with both labels (22 rows) were removed as contradictory, leaving {n_pm:,} records (85.0% ransomware). "
        f"UGRansome lost 64 duplicates and 184 contradictory rows ({n_ugr:,} records, 50.8% ransomware).",
        lead="Duplicates and contradictions. ")
    R.p("The cleaning code (notebook Section 3) consists of three functions: audit() reports types, missing values and "
        "duplicates; label_purity() detects leakage; clean() drops leakage columns, duplicates and contradictory rows. "
        + R.T("feats") + " categorises every feature and records the decision taken; " + R.T("splits") + " gives the "
        "stratified 70/15/15 split. Every learned transformation is fitted on the training split only.",
        lead="Code summary and cleaned dataset overview. ")
    R.table("feats", feats, "Feature categorisation (numerical vs. categorical) and cleaning decisions.", widths=[2.4, 3.0, 4.6, 6.0], font=8)
    R.table("splits", splits, "Stratified train/validation/test split after cleaning.", widths=[3, 2.2, 2.2, 2.4, 2.2], font=8.5)
    R.figure("01_class_balance", "Class balance before and after cleaning",
             "UGRansome is balanced, whereas PM is strongly imbalanced (85% ransomware) and must be re-weighted in training.")
    R.figure("02_leakage_columns", "Leakage evidence in UGRansome 'threats' and PM 'category'",
             "Every value of these columns belongs to a single class, so they were removed.", width=14)

    R.h("2.2 Embeddings and attention-weight visualisations", 2)
    R.p("The analyses in Sections 2.2–2.3 use the fine-tuned models described in Section 3; they are reported here to "
        "follow the structure of the brief. Each cleaned record becomes a sentence (Section 2.5), which the tokenizer "
        "splits into sub-word tokens; every token id is mapped to a learned 768-dimensional vector, and token, segment "
        "(E_A / E_B) and positional (P_i) embeddings are summed before the self-attention layers (Vaswani et al., 2017; "
        "Devlin et al., 2019).")
    ex = examples.copy()
    ex["raw record"] = ex["raw record"].str.slice(0, 150)
    R.table("examples", ex, "Sample data before and after the numerical-to-text transformation.", widths=[2.0, 7.4, 7.6], font=7.5)
    R.p(R.T("emb_ex") + " follows one PM record through the whole pipeline: raw counts, level words, token ids and "
        "finally its [CLS] embedding, which is the vector the classification head sees.",
        lead="Sample data before and after embedding. ")
    emb_show = emb_ex.copy()
    emb_show.loc[emb_show["stage"].str.contains("embedding"), "value"] = emb_show.loc[
        emb_show["stage"].str.contains("embedding"), "value"].map(
        lambda v: "[" + ", ".join(f"{float(x):.3f}" for x in v.strip("[]").split(",")) + ", …]")
    R.table("emb_ex", emb_show.assign(value=emb_show["value"].str.slice(0, 190)),
            "One PM record from raw values to tokens and to its fine-tuned [CLS] embedding.", widths=[3.6, 13.4], font=7.5)
    txt = "; ".join(f"{m} {silp.loc[m, 'before fine-tuning']:.2f} → {silp.loc[m, 'after fine-tuning']:.2f}" for m in silp.index)
    R.p(f"Before fine-tuning, the pre-trained [CLS] embeddings group records by source, not by class ("
        f"{R.F('17_embeddings_before_after')}, top row). Fine-tuning reorganises the space so that the classes separate; "
        f"the silhouette score by class rises for every model ({txt}).", lead="Embeddings. ")
    R.figure("17_embeddings_before_after", "[CLS] embeddings of the test set before and after fine-tuning (2-D PCA)",
             "Colour = class, marker = source. Fine-tuning turns a source-driven layout into a class-driven one.", width=14)
    R.p(f"{R.F('15_feature_attention')} shows how much last-layer [CLS] attention each feature phrase receives. On "
        f"UGRansome the models attend mostly to {', '.join(att_u)}; on PM to {', '.join(att_p)}. RoBERTa concentrates "
        f"strongly on the ransomware family, whereas BERT spreads attention more evenly. Token-level maps are in "
        f"Appendix B.", lead="Attention weights. ")
    R.figure("15_feature_attention", "Share of last-layer [CLS] attention per feature phrase",
             "Averaged over test records; address fields dominate on UGRansome, privilege counts share attention on PM.", width=15)
    R.p(f"Kernel SHAP ({int(rs['shap_nsamples'])} coalitions against {int(rs['shap_background'])} real background records) "
        f"and LIME ({int(rs['lime_samples'])} perturbations) were run on {int(rs['explained_records'])} test records per "
        f"model and source. Both explain whole feature phrases: an 'absent' phrase is replaced by the phrase of a real "
        f"training record, so every perturbed input is still a valid sentence. {R.F('20_local_explanations')} explains one "
        f"ransomware record per source with the best model. On the UGRansome record both methods agree that 'family "
        f"towerweb' is decisive (SHAP +0.22, LIME +0.32), while 'flag aps' and the very low USD amount pull towards "
        f"Benign. On the PM record the low read and read-execute levels push towards Ransomware in both methods, but "
        f"SHAP gives the low read-write-execute level a negative contribution where LIME gives a positive one – the two "
        f"methods agree on the strongest evidence and disagree on weaker features.",
        lead="Description of LIME and SHAP results. ")
    R.figure("20_local_explanations", "Local SHAP and LIME explanations of one ransomware record per source (best model)",
             "Orange bars push towards Ransomware, teal bars towards Benign.", width=14.5)

    R.h("2.3 Basic statistics (embedded features correlations)", 2)
    R.p(f"{R.F('03_triangular_correlation')} shows Spearman correlations. In UGRansome the numerical features are only "
        "weakly correlated with each other (|rho| ≤ 0.34) and with the label (netflow_bytes +0.26, clusters −0.26, usd "
        "+0.18), so no single number separates the classes. In PM, r, rw, rx and rwc are strongly inter-correlated "
        "(0.80–0.98); rwc has the strongest association with the label (−0.44: benign processes have more read-write-copy "
        "pages), followed by rw (−0.22) and rwx (+0.21).", lead="Feature correlations. ")
    R.figure("03_triangular_correlation", "Triangular Spearman correlation matrices of the numerical features and the label",
             "Weak, spread-out signal in UGRansome; strongly collinear privilege counts in PM.", width=14)
    R.p(f"Mutual information and Random Forest importance (Breiman, 2001) rank {', '.join(rf_u[:4])} highest for "
        f"UGRansome (mutual information favours {', '.join(mi_u[:3])}), while protocol, IP class and port carry almost no "
        f"information. For PM, {', '.join(rf_p[:4])} dominate and rwxc is nearly irrelevant (89% zeros).",
        lead="Feature relevance. ")
    R.figure("09_feature_relevance", "Feature relevance: mutual information and Random Forest importance",
             "Used for feature selection and later compared with the SHAP and LIME rankings (RQ1).", width=12.5)
    R.p(f"{R.F('18_embedding_feature_correlation')} correlates the first five principal components of the best model's "
        "embeddings with the scaled raw features. On PM the third component correlates strongly with r (−0.83), rx "
        "(−0.78), rw (−0.74) and rwc (−0.67); on UGRansome the first component tracks usd (+0.43) and netflow_bytes "
        "(+0.41). The model therefore re-discovered the order of the level words even though it only saw text. Sixteen principal components of these embeddings are included in the final CSV file.",
        lead="Embedded-feature correlations. ")
    R.figure("18_embedding_feature_correlation", "Spearman correlation between embedding components and scaled features",
             "Embedding directions encode the most relevant raw features.", width=14.5)
    R.p(f"Averaged over the three LLMs, SHAP ranks {', '.join(shap_u)} as the most important UGRansome features and "
        f"{', '.join(shap_p)} for PM; LIME agrees on the leading features ({R.F('19_global_importance_ugransome')}, "
        f"{R.F('19_global_importance_pm')}). {R.T('xq')} measures explanation quality. Replacing the single top-ranked "
        f"feature lowers the model's confidence by {q.loc['SHAP', 'fidelity_top1']:.3f} for SHAP, "
        f"{q.loc['LIME', 'fidelity_top1']:.3f} for LIME and {q.loc['Attention', 'fidelity_top1']:.3f} for attention, "
        f"against {q.loc['Random', 'fidelity_top1']:.3f} for a random ranking ({R.F('21_xai_fidelity')}). SHAP is far more "
        f"stable across random seeds ({q.loc['SHAP', 'stability_spearman']:.2f} vs {q.loc['LIME', 'stability_spearman']:.2f} "
        f"for LIME), and the global SHAP and LIME rankings agree with a mean Spearman correlation of {agree:.2f}. On PM "
        f"the confidence drops are small for every method because the models are already very confident, and for "
        f"RoBERTa on PM no method beats a random ranking consistently.", lead="Summary of LIME and SHAP interpretability. ")
    R.figure("19_global_importance_ugransome", "UGRansome: global importance from SHAP, LIME and attention per LLM",
             "Normalised mean |SHAP|, mean |LIME| and attention share; 'address' ranks first for every model.", width=15)
    R.figure("19_global_importance_pm", "Process Memory: global importance from SHAP, LIME and attention per LLM",
             "rwx, r and rx carry most of the SHAP importance; rwxc contributes almost nothing.", width=15)
    xq_s = xq.groupby(["source", "method"])[["fidelity_top1", "fidelity_top3", "stability_spearman", "seconds_per_instance"]].mean().reset_index()
    xq_s.loc[xq_s["method"].isin(["Attention", "Random"]), "stability_spearman"] = np.nan
    xq_s.columns = ["source", "method", "fidelity top-1", "fidelity top-3", "stability", "seconds/record"]
    xq_s = xq_s.fillna("–")
    R.table("xq", xq_s, "Explanation quality averaged over the three LLMs (fidelity = confidence drop; stability = Spearman between seeds).",
            widths=[2.6, 2.4, 2.6, 2.6, 2.4, 2.8], font=8)
    R.figure("21_xai_fidelity", "Deletion fidelity of SHAP, LIME, attention and a random ranking",
             "Drop in confidence after replacing the top-k features; higher means a more faithful explanation.", width=14)
    vl = hist.pivot(index="epoch", columns="model", values="val_loss")
    R.p(f"{R.F('12_llm_loss_curves')} shows the weighted training loss per step and the validation loss per epoch. "
        f"Training loss falls quickly during the first epoch and then flattens. Validation loss still decreased in the "
        f"last epoch for every model (BERT {vl['BERT'].iloc[0]:.3f} → {vl['BERT'].iloc[-1]:.3f}, RoBERTa "
        f"{vl['RoBERTa'].iloc[0]:.3f} → {vl['RoBERTa'].iloc[-1]:.3f}, DeBERTa {vl['DeBERTa'].iloc[0]:.3f} → "
        f"{vl['DeBERTa'].iloc[-1]:.3f}), so there is no sign of over-fitting and more epochs would probably still help. "
        f"Attention and SHAP agree only moderately (mean Spearman {agree_att:.2f}) and attention is the least faithful "
        f"ranking, which supports the view that attention is a window into the model rather than an explanation by "
        f"itself (Jain and Wallace, 2019).", lead="Attention and loss analysis. ")
    R.figure("12_llm_loss_curves", "Training and validation loss of the three LLMs",
             "Raw and smoothed training loss per step; validation loss per epoch.", width=15.5)

    R.h("2.4 Data visualisation", 2)
    R.p(f"{R.F('04_ugr_rate_by_category')} and {R.F('05_pm_boxplots_by_class')} address RQ1 descriptively. In UGRansome "
        "some families are strongly ransomware-leaning (TowerWeb, NoobCrypt, APT) and others benign-leaning (CryptoLocker, "
        "WannaCry, JigSaw); TCP flags R, ARF and APSF occur mostly in ransomware flows. In PM, benign processes have far "
        "more read-write-copy and read-write pages (medians 102 vs 31 and 191 vs 102), while ransomware has more "
        "read-write-execute pages (median 7 vs 5) with a much wider spread – consistent with code that unpacks and "
        "executes itself in memory.")
    R.figure("04_ugr_rate_by_category", "UGRansome: share of ransomware flows per family and per TCP flag",
             "Dashed line = overall ransomware rate; bars far from it mark informative categories.", width=14.5)
    R.figure("05_pm_boxplots_by_class", "Process Memory: page counts per privilege type by class (symlog scale)",
             "Benign processes hold more rwc/rw pages; ransomware holds more, and more variable, rwx pages.", width=13.5)
    sk = skew[["dataset", "feature", "skew_none", "chosen"]].copy()
    sk["skew_after"] = [row[f"skew_{row['chosen']}"] for _, row in skew.iterrows()]
    sk.columns = ["dataset", "feature", "skew before", "transform chosen", "skew after"]
    R.p("The training-set skewness of every numerical feature was measured. Features with |skew| > 0.5 were transformed "
        "with whichever of log1p, square root or Yeo-Johnson (Yeo and Johnson, 2000) brought skewness closest to zero; "
        "Box-Cox was not used because several features contain zeros, and Yeo-Johnson is its zero-safe generalisation. "
        f"{R.T('skew')} lists the result: btc falls from 10.9 to about 0 and rw from 12.7 to 0.11. rwxc remains skewed "
        f"because 89% of its values are zero, which no monotonic transform can make symmetric. "
        f"{R.F('06_ugr_skewness')} and {R.F('07_pm_skewness')} show the distributions before and after; "
        f"{R.F('08_all_scaled_features')} shows all features of both datasets after Min-Max scaling to [0, 1] in a "
        f"single graph, split by class.", lead="Skewness, normalisation and scaling. ")
    R.table("skew", sk, "Skewness before and after the automatically selected transformation (training split).",
            widths=[2.6, 3.0, 2.6, 3.4, 2.6], font=8)
    R.figure("06_ugr_skewness", "UGRansome numerical features before (top) and after (bottom) skewness correction",
             "Heavy right tails of usd, btc and netflow_bytes become roughly symmetric.", width=13.5)
    R.figure("07_pm_skewness", "Process Memory privilege counts before (top) and after (bottom) skewness correction",
             "Yeo-Johnson removes the long tails of all counts except the mostly-zero rwxc.", width=15.5)
    R.figure("08_all_scaled_features", "All numerical features of both datasets after transformation and Min-Max scaling",
             "Every feature now lies in [0, 1], so features and classes can be compared directly.", width=15.5)
    R.p("Unscaled, a single heavy-tailed feature such as rw (up to 7,217 pages) or usd (up to 126,379) dominates "
        "distance-based detectors such as K-NN and destabilises gradient-based training. After correction every feature "
        "contributes on a comparable scale, alert thresholds stay stable across data collected at different times, and "
        "analysts can compare features directly, which also makes explanations more meaningful. In operation the "
        "transforms and scalers fitted on training data must be versioned and re-applied unchanged to live telemetry, "
        "and refitted only when drift is detected.", lead="Impact for the NCF. ")

    R.h("2.5 Preprocessing and encoding", 2)
    R.p("Leakage-column removal, de-duplication, stratified splitting, skewness correction and Min-Max scaling, one-hot "
        "encoding of the categorical UGRansome features (classical models, DQN and AutoEncoder), and the "
        "numerical-to-text transformation (LLMs, TF-IDF model and GRU).", lead="Transformations applied. ")
    R.p("Each numerical feature is discretised with zero-aware quantile binning fitted on the training split ("
        + R.T("edges") + "): zero receives its own level, and positive values are cut at their 20/40/60/80% quantiles "
        "into 'very low', 'low', 'medium', 'high' and 'very high' (repeated edges are merged). Every feature becomes a "
        "phrase combining a readable name and its level or category, e.g. 'read write execute pages high' or 'flag aps'; "
        "the phrases are joined with ' | '. " + R.F("10_level_ransomware_rate") + " shows that the level tokens carry "
        "signal: in PM the 'medium' levels of r and rx and the 'low' level of rwx coincide with a much lower ransomware "
        "rate.", lead="Numerical-to-text. ")
    R.table("edges", edges, "Quantile bin edges learned on the training split (positive values).", widths=[2.4, 3.0, 1.8, 9.8], font=7.5)
    R.figure("10_level_ransomware_rate", "Ransomware rate behind each discretised level token (training split)",
             "Levels with rates far from the average are the tokens the models can exploit.", width=10.5)
    R.p("For the transformers, each record is a sentence pair '[CLS] A [SEP] B [SEP]' with the memory phrases in "
        "segment A, the network phrases in segment B and the word 'none' for the missing source. In BERT the segment "
        "embeddings E_A / E_B label the two sources exactly as in the framework of the brief; RoBERTa and DeBERTa-v3 "
        "have no segment embeddings and rely on the separator tokens, and DeBERTa encodes relative positions. Inputs "
        f"are at most 128 tokens (mean {llm_info['mean_tokens'].mean():.0f}). The final dataset "
        f"(Ndumiso_Mthethwa_preprocessed_NCF_data.csv, {n_ugr + n_pm:,} rows) contains the source, split, cleaned "
        "features, label, scaled features, LLM text and 16 principal components of the best model's [CLS] embedding.",
        lead="Encoding steps and final dataset readiness. ")

    # ======================================================================= 3 LLMs
    R.h("3. LLMs (BERT, RoBERTa and DeBERTa)")
    R.h("3.1 Model training, choice, evaluation and comparison", 2)
    R.bullets([
        ("BERT-base-uncased (110 M parameters). ", "The reference bidirectional encoder; its segment embeddings directly "
         "implement the dual-source E_A / E_B design."),
        ("RoBERTa-base (125 M). ", "The same architecture pre-trained longer on more data with dynamic masking, usually more "
         "robust to unusual inputs."),
        ("DeBERTa-v3-base (184 M). ", "Disentangled attention separates content from relative position, which suits "
         "structured sequences where a level word only makes sense next to its feature name."),
        ("Classical and neural baselines. ", "Logistic Regression (linear reference), K-Nearest Neighbours (named in RQ3), "
         "Random Forest (strong tabular model), TF-IDF + Logistic Regression (same tokens without context), a "
         "bidirectional GRU recurrent network (Cho et al., 2014) on the same token sequences (RNN in RQ3), and an "
         "AutoEncoder (Hinton and Salakhutdinov, 2006) whose 4-dimensional code feeds Logistic Regression and Random "
         "Forest (RQ5)."),
        ("Reinforcement learning (RL in RQ3). ", "A Deep Q-Network classifier (Mnih et al., 2015) treats classification as "
         "a sequential game (Lin, Chen and Qi, 2020): the agent sees one record per step, chooses a class and earns +1/−1 "
         "for minority-class decisions and a smaller ±(minority/majority) reward for the majority class, so imbalance is "
         "handled through the reward; misclassifying a minority record ends the episode. Experience replay and a target "
         "network stabilise learning."),
    ])
    R.p(f"One model per architecture is fine-tuned on both datasets at once ({n_train:,} training records) with AdamW "
        f"(Loshchilov and Hutter, 2019), learning rate 2e-5 with 10% linear warm-up and linear decay, batch size 32, "
        f"gradient clipping at 1.0 and {epochs} epochs on a 4-core CPU (no GPU was available; on a GPU the notebook uses "
        f"3 epochs and larger explanation samples). Class imbalance is handled with a group-balanced weighted "
        f"cross-entropy: PM-benign, PM-ransomware, UGRansome-benign and UGRansome-ransomware each contribute the same "
        f"total weight. The epoch with the best validation macro-F1 is kept, and the test set is used once. Baselines use "
        f"balanced class weights. DeBERTa-v3 is stored in 16-bit precision and produced NaN losses on the CPU until its "
        f"weights were loaded in 32-bit precision – a practical pitfall worth recording.", lead="Training setup. ")

    R.h("3.2 Model evaluation and comparison with the selected LLMs", 2)
    cols = ["model", "dataset", "accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc", "train_time_s", "infer_time_s"]
    table = results[cols].sort_values(["dataset", "f1_macro"], ascending=[False, False]).copy()
    table["train_time_s"] = table["train_time_s"].map(lambda v: f"{v:,.1f}")
    table["infer_time_s"] = table["infer_time_s"].map(lambda v: f"{v:.2f}")
    table.columns = ["model", "dataset", "acc.", "prec.", "recall", "F1", "macro-F1", "ROC-AUC", "train s", "infer s"]
    R.table("results", table, "Test-set results of all models (precision, recall and F1 for the Ransomware class; times in seconds).",
            widths=[4.4, 1.9, 1.1, 1.1, 1.1, 1.1, 1.3, 1.3, 1.6, 1.3], font=7)
    rf, knn, gru, dqn = "Random Forest", "K-Nearest Neighbours", "GRU (RNN)", "Deep Q-Network (RL)"
    R.p(f"On UGRansome the Random Forest is best (macro-F1 {res(rf, 'UGRansome'):.3f}, ROC-AUC "
        f"{res(rf, 'UGRansome', 'roc_auc'):.3f}), followed by the DQN ({res(dqn, 'UGRansome'):.3f}), the GRU "
        f"({res(gru, 'UGRansome'):.3f}) and K-NN ({res(knn, 'UGRansome'):.3f}); linear models reach only about "
        f"{res('Logistic Regression', 'UGRansome'):.2f}, so the decision boundary is non-linear. On PM the Random Forest "
        f"reaches {res(rf, 'PM'):.3f} and K-NN {res(knn, 'PM'):.3f}, whereas Logistic Regression ("
        f"{res('Logistic Regression', 'PM'):.3f}) pushes many ransomware processes into the benign class (recall "
        f"{res('Logistic Regression', 'PM', 'recall'):.2f}).", lead="Baselines. ")
    R.p(f"The best LLM on UGRansome is {best_llm['UGRansome']['model']} (macro-F1 {best_llm['UGRansome']['f1_macro']:.3f}, "
        f"ROC-AUC {best_llm['UGRansome']['roc_auc']:.3f}) and on PM {best_llm['PM']['model']} "
        f"({best_llm['PM']['f1_macro']:.3f}, ROC-AUC {best_llm['PM']['roc_auc']:.3f}). The LLMs reach recall 1.00 on PM "
        f"– no ransomware process is missed – but misclassify part of the rare benign processes, and on UGRansome they "
        f"trade recall for precision (precision ≈ 0.81–0.85). On PM they clearly beat the linear models, the GRU and the "
        f"DQN; on UGRansome they are only on a par with the linear models and stay below every non-linear baseline.",
        lead="LLMs. ")
    info = llm_info[["model", "parameters_millions", "train_time_s", "test_loss", "best_val_f1_macro", "mean_tokens"]].copy()
    info["parameters_millions"] = info["parameters_millions"].map(lambda v: f"{v:.0f}")
    info["train_time_s"] = info["train_time_s"].map(lambda v: f"{v / 60:.0f} min")
    info["mean_tokens"] = info["mean_tokens"].map(lambda v: f"{v:.0f}")
    info.columns = ["model", "parameters (M)", "fine-tuning time", "test loss", "best val. macro-F1", "mean tokens"]
    R.table("cost", info, "Computational cost and training summary of the fine-tuned LLMs.", widths=[2.6, 2.6, 2.8, 2.2, 3.0, 2.4], font=8)
    R.p(f"Fine-tuning took {mins.min():.0f}–{mins.max():.0f} minutes per model on the CPU, against about one second for "
        "the Random Forest and well under a minute for the DQN; test-set inference takes tens of seconds instead of a "
        "fraction of a second. On a GPU these times fall by one to two orders of magnitude, but the gap remains. The "
        "cost must therefore be justified by explainability and the single dual-source model rather than by accuracy.",
        lead="Computational cost. ")
    R.p(f"{R.F('13_roc_curves')} shows the ROC curves. On UGRansome the tree, recurrent and RL models dominate the LLMs "
        f"over the whole false-positive range (AUC 0.92–0.94 vs 0.80–0.82). On PM the LLM AUCs (0.94–0.95) match "
        f"Logistic Regression but stay below the Random Forest, K-NN, GRU and DQN: the LLM curves reach a true-positive "
        f"rate of 1.0 only at a false-positive rate of about 0.2, i.e. roughly one benign process in five is flagged, "
        f"which is the main weakness to address before deployment. "
        f"{R.F('14_llm_confusion_matrices')} gives the confusion matrices of the LLMs.", lead="ROC analysis. ")
    R.figure("13_roc_curves", "ROC curves of all models on the UGRansome and PM test sets",
             "LLMs are drawn as thick solid lines; the diagonal is a random classifier.", width=15)
    R.figure("14_llm_confusion_matrices", "Confusion matrices of the fine-tuned LLMs on both test sets",
             "PM: every ransomware process is detected; all errors are benign processes flagged as ransomware.", width=12)
    f1u, f1p = f1_change["UGRansome"], f1_change["PM"]
    R.p(f"Mission 2 asks for SHAP and LIME to improve the models, not only to explain them. Features were ranked by mean "
        f"|SHAP| and the smallest set carrying 90% of the importance was kept: {kept_n['UGRansome']} of "
        f"{all_n['UGRansome']} UGRansome features and {kept_n['PM']} of {all_n['PM']} PM features. Feeding only these "
        f"phrases to the already fine-tuned LLMs shortens the inputs by {tok_cut['UGRansome']:.0%} (UGRansome) and "
        f"{tok_cut['PM']:.0%} (PM) and cuts inference time by {time_cut['UGRansome']:.0%} and {time_cut['PM']:.0%}, while "
        f"macro-F1 changes by {f1u.min():+.3f} to {f1u.max():+.3f} on UGRansome and {f1p.min():+.3f} to {f1p.max():+.3f} on "
        f"PM ({R.T('enh')}). A Random Forest retrained on the same selected features changes by "
        f"{rf_change['UGRansome']:+.3f} (UGRansome) and {rf_change['PM']:+.3f} (PM): the removed features still carry some "
        f"information for a tree model on UGRansome but none on PM, so pruning is a deliberate accuracy–cost trade-off. "
        f"XAI therefore gives the NCF a principled way to exchange a small amount of accuracy for faster, simpler "
        f"models and shorter explanations.", lead="XAI-guided enhancement. ")
    et = enh.copy()
    et["mean_tokens"] = et["mean_tokens"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}")
    et["infer_time_s"] = et["infer_time_s"].map(lambda v: "–" if pd.isna(v) else f"{v:.1f}")
    et.columns = ["source", "model", "input", "features", "mean tokens", "macro-F1", "ROC-AUC", "infer s"]
    R.table("enh", et, "XAI-guided enhancement: all features vs SHAP-selected features (no retraining of the LLMs).",
            widths=[2.0, 3.8, 3.6, 1.4, 1.6, 1.6, 1.6, 1.4], font=7)
    R.figure("24_xai_enhancement", "XAI-guided enhancement: macro-F1 and input length with all vs SHAP-selected features",
             "On UGRansome the SHAP-selected inputs are half as long while macro-F1 stays within ±0.025.", width=13.5)

    R.h("3.3 Interpretation", 2)
    R.p("The embeddings determined both the strengths and the limits of the LLMs. Because every number becomes one of at "
        "most six level words, two records whose values fall into the same bins receive identical inputs; the fine "
        "distinctions that the Random Forest exploits on raw values are invisible to the transformers, which explains "
        "most of the accuracy gap on UGRansome. At the same time, the pre-trained embeddings of the level words already "
        "carry order ('low' < 'medium' < 'high'), so fine-tuning only had to align them with the label: silhouette scores "
        f"rose from about 0.02 to {silp['after fine-tuning'].min():.2f}–{silp['after fine-tuning'].max():.2f} and the "
        f"leading embedding components track the most relevant raw features ({R.F('18_embedding_feature_correlation')}). "
        f"DeBERTa produced the best-separated space, consistent with its relative-position attention linking each level "
        f"word to its feature name.", lead="How the embeddings influenced the results. ")
    R.p("Removing leakage changed the task from a trivial lookup to a realistic problem, the only setting in which model "
        "comparisons and explanations are meaningful. On short structured sentences the transformers have no long "
        "natural-language context to exploit, so their value lies elsewhere: one model reads both sources, its inputs and "
        "explanations use the analyst's own vocabulary, and the explanations are faithful enough on UGRansome to be "
        f"acted upon. With only {epochs} CPU epochs and a still-falling validation loss, the reported LLM scores are a "
        "lower bound.", lead="Final reflections on model performance. ")

    # ======================================================================= 4 conclusion
    R.h("4. Conclusion")
    R.h("4.1 Recap of key findings and answers to the research questions", 2)
    R.p("XAI and LLMs are integrated by (i) turning every record into readable feature phrases, (ii) fine-tuning one "
        "transformer on both sources as a memory/network sentence pair, (iii) explaining each prediction with SHAP and "
        "LIME on the same phrases, and (iv) accepting an explanation only after testing its fidelity and stability. "
        "This makes the decisions interpretable in the analyst's vocabulary and lets the explanations improve the model "
        "itself, although it did not raise raw accuracy above the Random Forest.",
        lead="Primary question – integrating XAI and LLMs. ")
    R.bullets([
        ("RQ1 – Key features. ", f"Network: the malicious address fields, TCP flag and ransomware family (SHAP: "
         f"{', '.join(shap_u)}; Random Forest: {', '.join(rf_u[:4])}); protocol, IP class and port are uninformative. "
         f"Memory: the privilege counts (SHAP: {', '.join(shap_p)}; Random Forest: {', '.join(rf_p[:4])}), while rwxc is "
         f"irrelevant. The label-revealing columns 'threats', 'category' and 'family' must be excluded."),
        ("RQ2 – How LIME and SHAP help. ", f"They turn a 768-dimensional decision into a short ranked list of phrases, "
         f"locally and globally. They are faithful – the top-1 confidence drop is {q.loc['SHAP', 'fidelity_top1']:.3f} "
         f"(SHAP) and {q.loc['LIME', 'fidelity_top1']:.3f} (LIME) versus {q.loc['Random', 'fidelity_top1']:.3f} for random "
         f"– and they outperform attention ({q.loc['Attention', 'fidelity_top1']:.3f}). They also guided input pruning "
         f"that cut the LLM inputs by {tok_cut['UGRansome']:.0%} on UGRansome."),
        ("RQ3 – Comparison with traditional methods. ", f"Random Forest {res(rf, 'UGRansome'):.3f}/{res(rf, 'PM'):.3f} "
         f"(UGRansome/PM macro-F1), K-NN {res(knn, 'UGRansome'):.3f}/{res(knn, 'PM'):.3f}, DQN (RL) "
         f"{res(dqn, 'UGRansome'):.3f}/{res(dqn, 'PM'):.3f}, GRU (RNN) {res(gru, 'UGRansome'):.3f}/{res(gru, 'PM'):.3f}, "
         f"LLMs {llm[llm['dataset'] == 'UGRansome']['f1_macro'].min():.3f}–{llm[llm['dataset'] == 'UGRansome']['f1_macro'].max():.3f}/"
         f"{llm[llm['dataset'] == 'PM']['f1_macro'].min():.3f}–{llm[llm['dataset'] == 'PM']['f1_macro'].max():.3f}. The "
         f"framework is less accurate than the tree, distance-based, recurrent and RL models on UGRansome (where it only matches "
         f"the linear models), beats the RNN and the RL agent on PM, and is the only approach that offers one model for both "
         f"sources with verified, readable explanations."),
        ("RQ4 – Limitations of LIME vs SHAP. ", f"LIME is unstable ({q.loc['LIME', 'stability_spearman']:.2f} rank "
         f"correlation between seeds) and sensitive to its kernel and sample size; SHAP is stable "
         f"({q.loc['SHAP', 'stability_spearman']:.2f}) but its cost grows with coalitions and background records (it was "
         f"faster here, {q.loc['SHAP', 'seconds_per_instance']:.1f} s vs {q.loc['LIME', 'seconds_per_instance']:.1f} s per "
         f"record, only because its sample was small). Both perturb features independently, ignoring the strong "
         f"correlations between privilege counts; both explain inputs, not internal reasoning; token-level SHAP on "
         f"sub-words is hard to read; and on PM neither was reliably better than random for RoBERTa (SHAP–LIME agreement "
         f"{rob_pm.loc['SHAP', 'agreement_with_LIME']:.2f}). Several seconds per record is too slow to explain every alert."),
        ("RQ5 – AutoEncoder feature extraction. ", f"Compressing all inputs into four dimensions slightly raised PM precision "
         f"(Random Forest {res(rf, 'PM', 'precision'):.3f} → {res('AutoEncoder + Random Forest', 'PM', 'precision'):.3f}) "
         f"and helped the linear model on PM ({res('Logistic Regression', 'PM'):.3f} → "
         f"{res('AutoEncoder + Logistic Regression', 'PM'):.3f} macro-F1), but lowered macro-F1 elsewhere (UGRansome "
         f"{res(rf, 'UGRansome'):.3f} → {res('AutoEncoder + Random Forest', 'UGRansome'):.3f}) and destroyed "
         f"interpretability: every code mixes several inputs ({R.F('11_autoencoder_code_correlation')}). It suits "
         f"compression and anomaly scoring, not explainable detection."),
    ])
    R.figure("11_autoencoder_code_correlation", "Correlation of the four AutoEncoder codes with the most correlated inputs",
             "Each code mixes many inputs, so decisions based on codes cannot be traced to single features.", width=14.5)
    R.h("4.2 Recommendations for the NCF", 2)
    R.bullets([
        ("Proactive detection. ", "Collect NetFlow/IPFIX records and endpoint memory telemetry (EDR), run the versioned "
         "numerical-to-text encoder, and use the Random Forest as a fast first-line filter with the dual-source "
         "transformer and its explanations for alerts that analysts must triage. Use the SHAP-selected inputs to keep "
         "inference cheap."),
        ("Forensic investigations. ", "Store the SHAP and LIME explanation with every alert: phrase-level evidence such as "
         "'read write execute pages very high' or 'flag r' gives investigators a starting point and documents why the "
         "system acted."),
        ("Compliance. ", "GDPR Articles 5 and 25 require data minimisation and privacy by design, so IP and Bitcoin "
         "addresses should be pseudonymised before training; Article 22 limits solely automated decisions with "
         "significant effects, so an analyst must confirm high-impact actions. The NIS2 Directive (EU 2022/2555) requires "
         "risk-management measures and incident reporting (early warning within 24 h, notification within 72 h), which "
         "auditable explanations support. Norway applies the GDPR through the EEA Agreement, and the EU AI Act "
         "(Regulation 2024/1689) adds transparency and logging expectations."),
        ("Operations. ", "Monitor drift in the level-token distributions, retrain periodically, track macro-F1 and the "
         "false-positive rate (analyst workload) rather than accuracy, and check that no label-revealing field enters "
         "the feature set."),
    ])
    R.h("4.3 Limitations and possible improvements", 2)
    R.bullets([
        f"Compute: {epochs} CPU epochs and one seed per transformer; GPU training, more epochs, hyper-parameter search and "
        "repeated runs with confidence intervals would strengthen the comparison.",
        "Information loss: five quantile levels discard detail; more bins, numeric tokens or a hybrid model that adds raw "
        "values to the [CLS] vector could close the gap to the Random Forest.",
        "Data: PM contains only 1,861 unique, consistent records and few benign processes, so its results are uncertain; "
        "random splits may place one family in both train and test, and a family- or time-based split would better "
        "measure zero-day generalisation.",
        "Fusion: the datasets are not linked by host, so the model never sees a host's network and memory evidence "
        "together; jointly collected data would allow true multi-modal fusion.",
        f"XAI: Kernel SHAP and LIME were run on {int(rs['explained_records'])} records per model and source with small "
        "samples; larger samples, correlation-aware SHAP and integrated gradients would give more reliable explanations.",
    ])

    # ======================================================================= references
    R.h("References")
    refs_list = [
        "Breiman, L. (2001) 'Random forests', Machine Learning, 45(1), pp. 5–32.",
        "Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H. and Bengio, Y. (2014) 'Learning phrase representations using RNN encoder–decoder for statistical machine translation', in Proceedings of EMNLP 2014, pp. 1724–1734.",
        "Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019) 'BERT: Pre-training of deep bidirectional transformers for language understanding', in Proceedings of NAACL-HLT 2019, pp. 4171–4186.",
        "European Parliament and Council of the European Union (2016) Regulation (EU) 2016/679 (General Data Protection Regulation). Official Journal of the European Union, L 119, pp. 1–88.",
        "European Parliament and Council of the European Union (2022) Directive (EU) 2022/2555 (NIS2 Directive). Official Journal of the European Union, L 333, pp. 80–152.",
        "European Parliament and Council of the European Union (2024) Regulation (EU) 2024/1689 (Artificial Intelligence Act). Official Journal of the European Union, L series, 12 July.",
        "He, P., Liu, X., Gao, J. and Chen, W. (2021) 'DeBERTa: Decoding-enhanced BERT with disentangled attention', in International Conference on Learning Representations (ICLR 2021).",
        "He, P., Gao, J. and Chen, W. (2023) 'DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing', in International Conference on Learning Representations (ICLR 2023).",
        "Hinton, G.E. and Salakhutdinov, R.R. (2006) 'Reducing the dimensionality of data with neural networks', Science, 313(5786), pp. 504–507.",
        "Jain, S. and Wallace, B.C. (2019) 'Attention is not explanation', in Proceedings of NAACL-HLT 2019, pp. 3543–3556.",
        "Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data mining: Formulation, detection, and avoidance', ACM Transactions on Knowledge Discovery from Data, 6(4), pp. 1–21.",
        "Lin, E., Chen, Q. and Qi, X. (2020) 'Deep reinforcement learning for imbalanced classification', Applied Intelligence, 50(8), pp. 2488–2502.",
        "Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L. and Stoyanov, V. (2019) 'RoBERTa: A robustly optimized BERT pretraining approach', arXiv preprint arXiv:1907.11692.",
        "Loshchilov, I. and Hutter, F. (2019) 'Decoupled weight decay regularization', in International Conference on Learning Representations (ICLR 2019).",
        "Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', in Advances in Neural Information Processing Systems 30, pp. 4765–4774.",
        "Mnih, V., Kavukcuoglu, K., Silver, D. et al. (2015) 'Human-level control through deep reinforcement learning', Nature, 518(7540), pp. 529–533.",
        "Nkongolo, M., van Deventer, J.P. and Kasongo, S.M. (2021) 'UGRansome1819: A novel dataset for anomaly detection and zero-day threats', Information, 12(10), 405.",
        "Ribeiro, M.T., Singh, S. and Guestrin, C. (2016) '\"Why should I trust you?\": Explaining the predictions of any classifier', in Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1135–1144.",
        "Singh, A., Ikuesan, R.A. and Venter, H. (2022) 'Ransomware detection using process memory', in Proceedings of the 17th International Conference on Cyber Warfare and Security (ICCWS 2022). Available at: arXiv:2203.16871.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł. and Polosukhin, I. (2017) 'Attention is all you need', in Advances in Neural Information Processing Systems 30, pp. 5998–6008.",
        "Wolf, T. et al. (2020) 'Transformers: State-of-the-art natural language processing', in Proceedings of EMNLP 2020: System Demonstrations, pp. 38–45.",
        "Yeo, I.-K. and Johnson, R.A. (2000) 'A new family of power transformations to improve normality or symmetry', Biometrika, 87(4), pp. 954–959.",
    ]
    for ref in refs_list:
        para = d.add_paragraph(ref)
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)
        para.paragraph_format.space_after = Pt(2)
        for r in para.runs:
            r.font.size = Pt(9)

    # ======================================================================= appendices
    R.h("Appendix A – Code listing")
    R.p("The complete, commented code is in AMLF_ransomware_LLM_XAI.ipynb (identical to amlf_pipeline.py), organised in "
        "the same order as this report: 1 configuration, 2 audit, 3 leakage and cleaning, 4 split, 5 EDA, 6 skewness and "
        "scaling, 7 feature relevance, 8 numerical-to-text, 9 baselines, 9.1 DQN, 10 LLM fine-tuning (10.1 loss/ROC, "
        "10.2 attention, 10.3 embeddings, 10.4 CSV export), 11 SHAP and LIME (11.1 plots, 11.2 XAI-guided enhancement) "
        "and 12 final comparison. A line-by-line explanation of every code line is provided separately "
        "(AMLF_code_explained_line_by_line.docx). All results are reproducible with seed 42.")
    R.p("Key excerpts (verbatim from the notebook) are reproduced below.", lead="Key code excerpts. ")
    src = (ROOT / "notebooks" / "amlf_pipeline.py").read_text(encoding="utf-8")
    for title, start, stop in [
        ("Zero-aware quantile binning (Section 8)", "def fit_bins", "def tokenise"),
        ("Dual-source sentence pairs and group-balanced weights (Section 10)", "def llm_frame", "def encode(tokenizer"),
        ("SHAP and LIME on feature phrases (Section 11)", "def make_predictor", "def deletion_drop"),
    ]:
        code = src[src.index(start):src.index(stop)].rstrip()
        R.p(title, italic=True, size=9)
        para = d.add_paragraph()
        para.paragraph_format.space_after = Pt(4)
        para.paragraph_format.left_indent = Cm(0.4)
        run = para.add_run(code)
        run.font.name, run.font.size = "Consolas", Pt(6.5)
    R.h("Appendix B – Additional plots", 1)
    R.figure("16_token_attention_maps", "Token-by-token last-layer attention maps for one ransomware record per source",
             "Bright cells show which tokens each token attends to.", width=13)
    R.figure("23_model_comparison", "Test macro-F1 and ROC-AUC of every model on both datasets",
             "Visual summary of the results table.", width=14.5)
    return R


def main():
    framework_figure()
    cover_figure()
    first = build({})              # pass 1: collect figure/table numbers
    final = build(first.found)     # pass 2: resolve cross-references
    OUT.parent.mkdir(exist_ok=True)
    final.doc.save(OUT)
    print("wrote", OUT, "| figures:", final.fig_no, "| tables:", final.tab_no)


if __name__ == "__main__":
    main()
