"""Build the report draft docs/AMLF_Report_Draft.docx from the tables and figures in outputs/.

Sections that depend on the GPU run (Section 10+ of the notebook) are filled automatically when
outputs/tables/12_all_results.csv contains LLM rows; otherwise clearly marked placeholders are inserted.
Run again after the Colab run:  python tools/build_report.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "docs" / "AMLF_Report_Draft.docx"

STUDENT = "Ndumiso Mthethwa"
PENDING = "[PENDING GPU RUN – this text is generated automatically from outputs/tables after running the notebook in Colab and re-running tools/build_report.py]"


# --------------------------------------------------------------------------- helpers
def field(paragraph, instr):
    """Insert a Word field (TOC, SEQ ...). Word fills it when fields are updated (F9 / on open)."""
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    text = OxmlElement("w:instrText")
    text.set(qn("xml:space"), "preserve")
    text.text = instr
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(text)
    run._r.append(sep)
    placeholder = paragraph.add_run("1" if instr.startswith("SEQ") else "Right-click → Update field to build this list.")
    run2 = paragraph.add_run()
    run2._r.append(end)
    return placeholder


class Report:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(11)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.1
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Cm(2.2)
            s.top_margin = s.bottom_margin = Cm(2.0)
        self.fig_no = 0
        self.tab_no = 0

    def h(self, text, level=1):
        self.doc.add_heading(text, level)

    def p(self, text, bold_lead=None, italic=False, pending=False):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_lead:
            para.add_run(bold_lead).bold = True
        run = para.add_run(text)
        run.italic = italic
        if pending:
            run.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
        return para

    def bullets(self, items, style="List Bullet"):
        for item in items:
            para = self.doc.add_paragraph(style=style)
            if isinstance(item, tuple):
                para.add_run(item[0]).bold = True
                para.add_run(item[1])
            else:
                para.add_run(item)

    def caption(self, kind, text):
        para = self.doc.add_paragraph(style="Caption")
        para.add_run(f"{kind} ")
        num = field(para, f"SEQ {kind} \\* ARABIC")
        if kind == "Figure":
            self.fig_no += 1
            num.text = str(self.fig_no)
        else:
            self.tab_no += 1
            num.text = str(self.tab_no)
        para.add_run(f". {text}")
        return f"{kind} {self.fig_no if kind == 'Figure' else self.tab_no}"

    def figure(self, name, caption, width=16.0):
        path = FIG / f"{name}.png"
        if path.exists():
            self.doc.add_picture(str(path), width=Cm(width))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            self.p(f"[Figure '{name}.png' is produced by the notebook's GPU section – insert after the Colab run.]", pending=True)
        return self.caption("Figure", caption)

    def table(self, df, caption, widths=None, font=8.5):
        ref = self.caption("Table", caption)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        for c, col in zip(t.rows[0].cells, df.columns):
            c.text = str(col)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for c, v in zip(cells, row.values):
                c.text = f"{v:.3f}" if isinstance(v, float) else str(v)
        for row in t.rows:
            for i, c in enumerate(row.cells):
                if widths:
                    c.width = Cm(widths[i])
                for para in c.paragraphs:
                    for r in para.runs:
                        r.font.size = Pt(font)
        self.doc.add_paragraph()
        return ref

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def read(name):
    path = TAB / name
    return pd.read_csv(path) if path.exists() else None


def framework_figure():
    """Draw the AMLF overview diagram (report structure graph)."""
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.axis("off")
    boxes = [
        (0.02, 0.62, "UGRansome\n(network traffic,\nexternal C2 behaviour)", "#d8e6f0"),
        (0.02, 0.18, "Process Memory\n(memory privileges,\ninternal traces)", "#d8e6f0"),
        (0.19, 0.40, "§2.1 Audit & cleaning\nleakage removal,\nde-duplication", "#e9f0e1"),
        (0.35, 0.40, "§2.4–2.5 Skewness fix,\nMin-Max scaling,\nfeature relevance", "#e9f0e1"),
        (0.51, 0.40, "§2.5 Numerical-to-text\nquantile binning →\nfeature phrases", "#e9f0e1"),
        (0.67, 0.62, "§3 Dual-source LLMs\nBERT / RoBERTa / DeBERTa\n[CLS] A=memory [SEP] B=network", "#fde2cf"),
        (0.67, 0.18, "§3 Baselines\nLR, K-NN, RF, TF-IDF,\nGRU (RNN), AutoEncoder", "#fde2cf"),
        (0.84, 0.62, "§3.2 Evaluation\nloss, ROC-AUC, F1, time,\nattention, embeddings", "#f4e3f0"),
        (0.84, 0.18, "§3.3 XAI\nSHAP & LIME: fidelity,\nstability, agreement", "#f4e3f0"),
    ]
    for x, y, text, colour in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.145, 0.24, facecolor=colour, edgecolor="#333", lw=1.2))
        ax.text(x + 0.0725, y + 0.12, text, ha="center", va="center", fontsize=9.5)
    arrows = [((0.165, 0.74), (0.19, 0.56)), ((0.165, 0.30), (0.19, 0.46)), ((0.335, 0.52), (0.35, 0.52)),
              ((0.495, 0.52), (0.51, 0.52)), ((0.655, 0.56), (0.67, 0.70)), ((0.655, 0.46), (0.67, 0.30)),
              ((0.815, 0.74), (0.84, 0.74)), ((0.815, 0.30), (0.84, 0.30)), ((0.9125, 0.62), (0.9125, 0.42))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
    ax.text(0.5, 0.02, "§4 Findings, limitations and recommendations for the Norwegian Cybersecurity Firm (NCF)",
            ha="center", fontsize=10.5, style="italic")
    ax.set_title("Advanced Machine Learning Framework (AMLF): structure of the work and of this report", fontsize=12)
    plt.savefig(FIG / "00_framework_overview.png", dpi=200, bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------- content
def build():
    framework_figure()
    audit = read("01_raw_audit.csv")
    leak = read("02_leakage_check.csv")
    feats = read("03_feature_categorisation.csv")
    splits = read("04_split_sizes.csv")
    skew = read("05_skewness_transforms.csv")
    rel = read("06_feature_relevance.csv")
    edges = read("07_bin_edges.csv")
    examples = read("08_numeric_to_text_examples.csv")
    results = read("12_all_results.csv")
    if results is None:
        results = read("09_baseline_results.csv")
    llm_info = read("10_llm_training_summary.csv")
    sil = read("14_embedding_silhouette.csv")
    emb_ex = read("15_embedding_example.csv")
    att = read("13_feature_attention.csv")
    xg = read("16_xai_global_importance.csv")
    xq = read("17_xai_quality.csv")
    has_llm = results is not None and (results["family"] == "LLM").any()
    rs = read("19_run_settings.csv")
    rs = rs.iloc[0] if rs is not None else pd.Series({"device": "cuda", "epochs": 3, "explained_records": 40,
                                                      "shap_nsamples": 300, "shap_background": 10, "lime_samples": 1000})
    on_gpu = rs["device"] == "cuda"

    base = results[results["family"] != "LLM"]
    best_base = {d: base[base["dataset"] == d].sort_values("f1_macro", ascending=False).iloc[0] for d in ["UGRansome", "PM"]}
    rf = {d: base[(base["dataset"] == d) & (base["model"] == "Random Forest")].iloc[0] for d in ["UGRansome", "PM"]}
    knn = {d: base[(base["dataset"] == d) & (base["model"] == "K-Nearest Neighbours")].iloc[0] for d in ["UGRansome", "PM"]}
    gru = {d: base[(base["dataset"] == d) & (base["model"] == "GRU (RNN)")].iloc[0] for d in ["UGRansome", "PM"]}
    ae_rf = {d: base[(base["dataset"] == d) & (base["model"] == "AutoEncoder + Random Forest")].iloc[0] for d in ["UGRansome", "PM"]}
    ae_lr = {d: base[(base["dataset"] == d) & (base["model"] == "AutoEncoder + Logistic Regression")].iloc[0] for d in ["UGRansome", "PM"]}
    lr = {d: base[(base["dataset"] == d) & (base["model"] == "Logistic Regression")].iloc[0] for d in ["UGRansome", "PM"]}
    sp = splits.set_index(["dataset", "split"])

    R = Report()
    d = R.doc

    # ---------------- cover
    for _ in range(4):
        d.add_paragraph()
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Ransomware Detection Using LLM and XAI Techniques")
    r.bold, r.font.size = True, Pt(26)
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("An Advanced Machine Learning Framework (AMLF) integrating BERT, RoBERTa and DeBERTa\nwith SHAP and LIME on network-traffic and process-memory data")
    r.font.size = Pt(14)
    d.add_paragraph()
    for line in ["Assignment 4", f"Name: {STUDENT}", "Student number: [your student number]",
                 "Course: [course code and name]", "Instructor: [instructor name]",
                 "Department of Informatics, University of Pretoria", "Submission date: [date]"]:
        t = d.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        t.add_run(line).font.size = Pt(13)
    R.page_break()

    # ---------------- front matter
    R.h("Table of Contents", 1)
    field(d.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u')
    R.h("List of Figures", 1)
    field(d.add_paragraph(), 'TOC \\h \\z \\c "Figure"')
    R.h("List of Tables", 1)
    field(d.add_paragraph(), 'TOC \\h \\z \\c "Table"')
    R.p("Note: open the document in Microsoft Word and press Ctrl+A then F9 (or right-click → Update field) to fill the "
        "table of contents and the lists of figures and tables.", italic=True)
    R.page_break()

    # ---------------- 1 introduction
    R.h("1. Introduction")
    R.h("1.1 Overview of the datasets and the goal", 2)
    R.p("Ransomware attacks are increasingly evasive and adaptive, and security analysts and regulators expect detection "
        "systems not only to be accurate but also to justify their decisions. This assignment designs an Advanced Machine "
        "Learning Framework (AMLF) for a Norwegian cybersecurity firm (NCF) that combines transformer-based large language "
        "models (LLMs) – BERT (Devlin et al., 2019), RoBERTa (Liu et al., 2019) and DeBERTa (He et al., 2021; He, Gao and "
        "Chen, 2023) – with the post-hoc explanation methods SHAP (Lundberg and Lee, 2017) and LIME (Ribeiro, Singh and "
        "Guestrin, 2016) to classify records as Benign or Ransomware.")
    ua, pa = audit[audit.iloc[:, 0] == "UGRansome"], audit[audit.iloc[:, 0] == "PM"]
    R.p(f"Two complementary datasets are used. UGRansome (Nkongolo, van Deventer and Kasongo, 2021) contains "
        f"{10000:,} network-flow records with {len(ua) - 1} features (protocol, TCP flags, ransomware family, Bitcoin "
        f"addresses, BTC/USD amounts, NetFlow bytes, cluster, port, time) and captures command-and-control behaviour "
        f"external to the host. The Process Memory (PM) dataset contains {10186:,} records describing the memory pages "
        f"of a running process by access privilege (r, rw, rx, rwc, rwx, rwxc), together with category, family and "
        f"label, and captures internal execution behaviour. [Add the PM dataset citation given on ClickUP/Kaggle.] "
        f"The goal is a binary classifier per record that is accurate on both sources and whose decisions can be "
        f"explained at feature level.")
    R.h("1.2 Purpose of the assignment and research questions", 2)
    R.p("The purpose is to demonstrate the full pipeline – data preparation, numerical-to-text transformation, "
        "fine-tuning of three transformer models, rigorous evaluation against classical baselines and explainability. "
        "The primary research question is: how can XAI and LLMs be integrated to improve the interpretability of "
        "ransomware classification? It is broken down into five sub-questions:")
    R.bullets(["RQ1 – Which UGRansome and PM features are crucial for ransomware classification?",
               "RQ2 – How do LIME and SHAP improve the interpretability of the classification models?",
               "RQ3 – How does the LLM-XAI framework perform compared with traditional methods (K-NN, RNN, etc.)?",
               "RQ4 – What are the limitations of LIME versus SHAP when explaining BERT, RoBERTa and DeBERTa?",
               "RQ5 – To what extent does a feature-extraction algorithm (AutoEncoder) enhance interpretability and precision?"])
    R.h("1.3 Structure of the report", 2)
    R.p("Figure 1 summarises the framework and maps each stage to a section of this report. Section 2 describes data "
        "preparation (cleaning, statistics, visualisation, normalisation and the numerical-to-text encoding). Section 3 "
        "covers model choice, training, evaluation, attention and embedding analysis, and the SHAP/LIME results. "
        "Section 4 answers the research questions, gives recommendations for the NCF and discusses limitations.")
    R.figure("00_framework_overview", "Structure of the AMLF framework and of this report.")

    # ---------------- 2 data preparation
    R.h("2. Data Preparation")
    R.h("2.1 Data cleaning", 2)
    R.p("Missing and unknown values. ", bold_lead=None)
    d.paragraphs[-1].runs[0].bold = True
    d.paragraphs[-1].add_run(
        "UGRansome has no missing values. In PM, the 'family' column is missing for 1,364 records (all benign "
        "applications). No imputation was needed because 'family' was removed for a more serious reason (leakage, "
        "below). The data types were consistent (numeric counts and amounts, text categories).")
    para = R.p("Inconsistencies and target leakage. ")
    para.runs[0].bold = True
    para.add_run(
        "A 'label purity' check measured, for every candidate column, the average share of the majority class within "
        "each of its values (Table 1). UGRansome 'threats' has purity 1.00: Blacklist, Botnet, DoS, NerisBotnet and Spam "
        "are always labelled Ransomware, while Scan, Port Scanning, SSH and UDP Scan are always Benign (Figure 3). PM "
        "'category' (Ransomware vs. Utilities, Games, Office …) and 'family' (ransomware names vs. application genres) "
        "also have purity 1.00. Such columns encode the label definition itself; a model using them would score "
        "close to 100% but learn nothing transferable – a classic case of target leakage (Kaufman et al., 2012). An "
        "earlier version of this work that kept them reached a misleading accuracy of 1.0. They were therefore excluded.")
    R.table(leak.assign(mean_label_purity=leak["mean_label_purity"].round(3)), "Label purity of candidate columns (1.0 = the column reveals the label).", font=9)
    para = R.p("Duplicates and contradictions. ")
    para.runs[0].bold = True
    u, pm = sp.loc["UGRansome"], sp.loc["PM"]
    n_ugr, n_pm = int(u["rows"].sum()), int(pm["rows"].sum())
    para.add_run(
        f"PM contained 6,221 exact duplicate rows. After removing the leakage columns, only the six privilege counts "
        f"remain and many records become identical; keeping them would place copies of the same record in both "
        f"training and test sets and inflate scores. Duplicates were removed (10,186 → 1,883 rows) and 11 feature "
        f"vectors that occur with both labels (22 rows) were removed as contradictory, leaving {n_pm:,} records "
        f"(85.0% ransomware). The same procedure on UGRansome removed 64 duplicates and 184 contradictory rows "
        f"({n_ugr:,} records, 50.8% ransomware). Text values were trimmed of surrounding whitespace.")
    para = R.p("Cleaned dataset overview and feature categorisation. ")
    para.runs[0].bold = True
    para.add_run("Table 2 categorises every feature and records the decision taken; Table 3 gives the stratified "
                 "70/15/15 train/validation/test split. All learned transformations are fitted on the training split only.")
    R.table(feats, "Feature categorisation (numerical vs. categorical) and cleaning decisions.", widths=[2.6, 3.2, 4.8, 5.6], font=8.5)
    R.table(splits, "Stratified train/validation/test split after cleaning.", font=9)
    R.figure("01_class_balance", "Class counts before and after cleaning and the cleaned class shares. UGRansome is "
             "balanced, whereas PM is strongly imbalanced (85% ransomware), which must be handled during training.")
    R.figure("02_leakage_columns", "Leakage evidence: each value of UGRansome 'threats' and PM 'category' belongs to a "
             "single class, so these columns were removed.")

    R.h("2.2 Embeddings and attention-weight visualisations", 2)
    R.p("Each cleaned record is turned into a sentence (Section 2.5), tokenised into sub-word tokens and mapped to dense "
        "vectors by the transformer's embedding layer, where token, segment and positional embeddings are summed "
        "(Vaswani et al., 2017; Devlin et al., 2019). Table 4 traces one PM record from raw values to its text "
        "sequence; after fine-tuning, the same record is represented by its 768-dimensional [CLS] embedding (Section 3.3).")
    ex = examples.copy()
    ex["raw record"] = ex["raw record"].str.slice(0, 160)
    R.table(ex, "Sample data before and after the numerical-to-text transformation.", widths=[2.2, 7.0, 7.0], font=8)
    R.p("Attention weights, SHAP and LIME results are presented with the models in Sections 3.2 and 3.3 because they "
        "require the fine-tuned networks. In brief: SHAP attributes each prediction to feature phrases with Shapley "
        "values computed against realistic background records; LIME fits a local linear surrogate around each record; "
        "attention shows where the [CLS] token looks. All three are computed on the same interpretable units (the "
        "feature phrases) so that they can be compared directly.")

    R.h("2.3 Basic statistics (feature correlations and relevance)", 2)
    R.p("Figure 4 shows Spearman correlations in a triangular layout. In UGRansome the numerical features are only "
        "weakly correlated with each other (|rho| <= 0.34) and with the label: netflow_bytes (+0.26), clusters (-0.26) "
        "and usd (+0.18) show the strongest, still weak, associations, so no single numeric signal separates the "
        "classes. In PM the counts r, rw, rx and rwc are strongly inter-correlated (0.80-0.98: processes with many "
        "pages have many pages of every type); rwc has the strongest association with the label (-0.44, benign "
        "processes have more read-write-copy pages), followed by rw (-0.22) and rwx (+0.21).")
    R.figure("03_triangular_correlation", "Triangular Spearman correlation matrices of the numerical features and the label.")
    top_u = rel[rel["dataset"] == "UGRansome"].sort_values("rf_importance", ascending=False)["feature"].tolist()
    top_p = rel[rel["dataset"] == "PM"].sort_values("rf_importance", ascending=False)["feature"].tolist()
    mi_u = rel[rel["dataset"] == "UGRansome"].sort_values("mutual_information", ascending=False)["feature"].tolist()
    R.p(f"Feature relevance (Figure 5) was measured with mutual information and Random Forest importance (Breiman, "
        f"2001). For UGRansome the Random Forest ranks {', '.join(top_u[:4])} highest, while mutual information favours "
        f"{', '.join(mi_u[:3])}; protocol, IP class and port carry almost no information. For PM, {', '.join(top_p[:4])} "
        f"dominate and rwxc is nearly irrelevant (it is zero for most records). These rankings are later compared with "
        f"the SHAP/LIME rankings of the LLMs (RQ1).")
    R.figure("09_feature_relevance", "Feature relevance: mutual information and Random Forest importance per original feature.")
    if att is not None and sil is not None:
        R.p("Embedded-feature correlations, attention and loss: see Sections 3.2 and 3.3. The fine-tuned embeddings "
            "correlate strongly with the most relevant raw features, the loss decreases smoothly, and the attention "
            "profiles concentrate on a few feature phrases.")
    else:
        R.p("Embedded-feature correlations (Figure 'embedding components vs scaled features'), the attention profile and "
            "the loss analysis are produced in the GPU part of the notebook and are discussed in Section 3. " + PENDING, pending=True)

    R.h("2.4 Data visualisation and normalisation", 2)
    R.p("Figures 6 and 7 address RQ1 from a descriptive angle. In UGRansome (Figure 6) some families are strongly "
        "ransomware-leaning (TowerWeb, NoobCrypt, APT) and others benign-leaning (CryptoLocker, WannaCry, JigSaw), and "
        "TCP flags R, ARF and APSF occur mostly in ransomware flows, whereas ASF, APS and APRSF lean benign. In PM "
        "(Figure 7) benign processes have far more read-write-copy and read-write pages (medians 102 vs 31 and 191 vs "
        "102), while ransomware processes have more read-write-execute pages (median 7 vs 5) with a much wider spread – "
        "consistent with code that unpacks and executes itself in memory.")
    R.figure("04_ugr_rate_by_category", "UGRansome: share of ransomware flows per family and per TCP flag (dashed line = overall rate).")
    R.figure("05_pm_boxplots_by_class", "Process Memory: page counts per privilege type for benign and ransomware processes (symlog scale).")
    sk = skew[["dataset", "feature", "skew_none", "chosen"]].copy()
    sk["skew_after"] = [row[f"skew_{row['chosen']}"] for _, row in skew.iterrows()]
    sk.columns = ["dataset", "feature", "skew before", "transform chosen", "skew after"]
    R.p("Skewness and normalisation. The training-set skewness of every numerical feature was measured. Features with "
        "|skew| > 0.5 were transformed with whichever of log1p, square root or Yeo-Johnson (Yeo and Johnson, 2000) "
        "brought skewness closest to zero; Box-Cox was not used because several features contain zeros (Yeo-Johnson is "
        "its zero-safe generalisation). Table 5 lists the result: e.g. btc falls from skew 10.9 to about 0, rw from a "
        "heavy right tail to near symmetry. rwxc remains skewed because 89% of its values are zero – no monotonic "
        "transform can make such a variable symmetric. Figures 8–9 show the distributions before and after, and "
        "Figure 10 shows all features after Min-Max scaling to [0, 1] in a single graph, split by class.")
    R.table(sk, "Skewness before and after the automatically selected transformation (training split).", font=9)
    R.figure("06_ugr_skewness", "UGRansome numerical features before (top) and after (bottom) skewness correction.")
    R.figure("07_pm_skewness", "Process Memory privilege counts before (top) and after (bottom) skewness correction.")
    R.figure("08_all_scaled_features", "All numerical features of both datasets after transformation and Min-Max scaling, by class.")
    R.p("Impact for the NCF. Unscaled, a single heavy-tailed feature such as rw (up to 7,217 pages) or usd (up to "
        "126,379) would dominate distance-based detectors such as K-NN and destabilise gradient-based models. After "
        "correction, every feature contributes on a comparable scale, thresholds become more stable across data "
        "collected at different times, and analysts can compare features directly – which also makes explanations "
        "more meaningful. In operation, the transforms and scalers fitted on training data must be versioned and "
        "re-applied unchanged to live traffic, and refitted only when drift is detected.")

    R.h("2.5 Preprocessing and encoding", 2)
    R.p("Transformations applied: leakage-column removal, de-duplication, stratified split, skewness correction and "
        "Min-Max scaling (for classical models), one-hot encoding of categorical UGRansome features (for classical "
        "models), and the numerical-to-text transformation (for the LLMs, the TF-IDF model and the GRU).")
    R.p("Numerical-to-text. Each numerical feature is discretised with zero-aware quantile binning fitted on the "
        "training split: zero receives its own level ('zero'), and positive values are cut at their 20/40/60/80% "
        "quantiles into the ordinal words 'very low', 'low', 'medium', 'high' and 'very high' (repeated edges are "
        "merged, so a feature may have fewer levels). Every feature becomes a phrase that combines a readable name "
        "and the level or category, e.g. 'read write execute pages high' or 'flag aps'; the phrases of a record are "
        "joined with ' | '. Natural-language words were chosen deliberately so the pre-trained vocabularies of the "
        "three models already contain them. Figure 11 shows that the level tokens carry signal: in PM, the 'medium' "
        "levels of r and rx and the 'low' level of rwx coincide with a much lower ransomware rate.")
    R.table(edges, "Quantile bin edges learned on the training split (positive values).", font=8.5)
    R.figure("10_level_ransomware_rate", "Ransomware rate behind each discretised level token (training split).")
    R.p("Encoding and readiness. For the transformers, each record is encoded as a sentence pair: segment A holds the "
        "memory tokens and segment B the network tokens, with the word 'none' for the missing source, i.e. '[CLS] A "
        "[SEP] B [SEP]'. In BERT the segment embeddings E_A/E_B label the two sources exactly as in the framework "
        "diagram of the brief; positional embeddings keep the token order; RoBERTa and DeBERTa-v3 do not use segment "
        "embeddings and rely on the separator tokens. The final preprocessed dataset "
        "(Ndumiso_Mthethwa_preprocessed_NCF_data.csv, 11,613 rows) contains the source, split, cleaned features, "
        "label, scaled features, LLM text and 16 PCA components (emb_pc01–emb_pc16) of the best model's fine-tuned "
        "[CLS] embedding.")

    # ---------------- 3 LLMs
    R.h("3. LLMs (BERT, RoBERTa and DeBERTa)")
    R.h("3.1 Model training, choice and justification", 2)
    R.bullets([
        ("BERT-base-uncased (110 M parameters). ", "The reference bidirectional encoder pre-trained with masked language "
         "modelling; its segment embeddings directly implement the dual-source (E_A/E_B) design."),
        ("RoBERTa-base (125 M). ", "Same architecture trained longer on more data with dynamic masking; usually more "
         "robust to varied inputs."),
        ("DeBERTa-v3-base (184 M). ", "Disentangled attention separates content and relative position, which suits "
         "structured sequences where the meaning of a token depends on the feature name before it."),
        ("Baselines. ", "Logistic Regression (linear), K-Nearest Neighbours (named in RQ3), Random Forest (strong tabular "
         "model), TF-IDF + Logistic Regression (same tokens, no context), a bidirectional GRU (recurrent neural network, "
         "Cho et al., 2014) on the same token sequences, and an AutoEncoder (Hinton and Salakhutdinov, 2006) whose "
         "4-dimensional code feeds Logistic Regression and Random Forest (RQ5). Reinforcement learning was not "
         "implemented because detection here is a supervised one-shot decision without a sequential reward signal."),
    ])
    R.p("Training setup. One model per architecture is fine-tuned on both datasets simultaneously (dual-source "
        "learning) with AdamW (Loshchilov and Hutter, 2019), learning rate 2e-5, linear warm-up over 10% of steps then "
        f"linear decay, batch size 32, maximum 128 tokens, {int(rs['epochs'])} epochs and gradient clipping at 1.0, "
        + ("with mixed precision on a GPU. " if on_gpu else "on a 4-core CPU (no GPU was available, so the number of "
           "epochs and the explanation sample sizes were reduced; the notebook uses 3 epochs and larger samples on a GPU). ")
        + "Class imbalance is handled with a group-balanced weighted cross-entropy: each (source, class) group – PM "
        "benign, PM ransomware, UGRansome benign, UGRansome ransomware – contributes the same total weight. The epoch "
        "with the best validation macro-F1 is kept; the test set is used only once for the final evaluation. "
        "Baselines use balanced class weights.")

    R.h("3.2 Model evaluation and comparison", 2)
    cols = ["model", "dataset", "accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc", "train_time_s"]
    res = results[cols].copy()
    res = res.sort_values(["dataset", "f1_macro"], ascending=[True, False])
    R.table(res, "Test-set results of all models (precision, recall and F1 for the Ransomware class; times in seconds).",
            widths=[4.6, 1.9, 1.3, 1.3, 1.3, 1.2, 1.3, 1.3, 1.5], font=7.5)
    R.p(f"Baselines. On UGRansome the Random Forest is the strongest baseline (macro-F1 {rf['UGRansome']['f1_macro']:.3f}, "
        f"ROC-AUC {rf['UGRansome']['roc_auc']:.3f}), followed by the GRU ({gru['UGRansome']['f1_macro']:.3f}) and K-NN "
        f"({knn['UGRansome']['f1_macro']:.3f}); linear models reach only about {lr['UGRansome']['f1_macro']:.2f}, showing "
        f"that the decision boundary is non-linear. Once leakage is removed, UGRansome is a genuinely hard problem. On PM "
        f"the Random Forest reaches macro-F1 {rf['PM']['f1_macro']:.3f} and K-NN {knn['PM']['f1_macro']:.3f}, but "
        f"Logistic Regression only {lr['PM']['f1_macro']:.3f}: with balanced class weights it pushes many ransomware "
        f"processes into the benign class (recall {lr['PM']['recall']:.2f}), which macro-F1 exposes.")
    if has_llm:
        llm = results[results["family"] == "LLM"]
        bl = {dd: llm[llm["dataset"] == dd].sort_values("f1_macro", ascending=False).iloc[0] for dd in ["UGRansome", "PM"]}
        lines = []
        for dd in ["UGRansome", "PM"]:
            diff = bl[dd]["f1_macro"] - best_base[dd]["f1_macro"]
            lines.append(f"On {dd} the best LLM is {bl[dd]['model']} (macro-F1 {bl[dd]['f1_macro']:.3f}, ROC-AUC "
                         f"{bl[dd]['roc_auc']:.3f}), which is {abs(diff):.3f} {'above' if diff >= 0 else 'below'} the best "
                         f"baseline ({best_base[dd]['model']}, {best_base[dd]['f1_macro']:.3f}).")
        R.p("LLMs. " + " ".join(lines))
        info = llm_info[["model", "parameters_millions", "train_time_s", "test_loss", "best_val_f1_macro", "mean_tokens"]]
        R.table(info, "Computational cost and training summary of the fine-tuned LLMs.", font=9)
        fastest = info.sort_values("train_time_s").iloc[0]
        slowest = info.sort_values("train_time_s").iloc[-1]
        R.p(f"Computational cost. Fine-tuning took between {fastest['train_time_s'] / 60:.0f} minutes ({fastest['model']}) "
            f"and {slowest['train_time_s'] / 60:.0f} minutes ({slowest['model']}) on the {'GPU' if on_gpu else 'CPU'}, against "
            f"about one second for the Random Forest, and inference on the test set takes tens of seconds instead of a "
            f"fraction of a second. This cost has to be justified by gains in robustness, cross-source learning or "
            f"explainability rather than raw accuracy.")
    else:
        R.p("LLMs. " + PENDING, pending=True)
    R.figure("12_llm_loss_curves", "Training loss per step (raw and smoothed) and validation loss per epoch for the three LLMs.")
    if has_llm:
        R.p("Loss analysis. The training loss falls quickly during the first epoch and then flattens; the validation "
            "loss after each epoch shows whether additional epochs still help or begin to over-fit. The best epoch "
            "by validation macro-F1 was retained for each model (Table 8). Two epochs were enough for the validation loss to keep falling, "
            "so more epochs on a GPU would probably still improve the LLMs.")
    R.figure("13_roc_curves", "ROC curves of all models on the UGRansome and PM test sets (LLMs drawn as thick solid lines).")
    R.figure("15_feature_attention", "Share of last-layer [CLS] attention received by each feature phrase (averaged over test records).")
    if has_llm and att is not None:
        tops = []
        for dd in ["UGRansome", "PM"]:
            a = att[att["source"] == dd].groupby("feature")["attention"].mean().sort_values(ascending=False)
            tops.append(f"{dd}: {', '.join(a.index[:3])}")
        R.p("Attention weights. The [CLS] token concentrates its attention on " + "; ".join(tops) + ". Attention "
            "is a useful window into what the model reads, but it is not by itself a faithful explanation "
            "(Jain and Wallace, 2019); Section 3.3 therefore checks it against SHAP and LIME with a fidelity test.")

    R.h("3.3 Interpretation", 2)
    R.figure("17_embeddings_before_after", "2-D PCA of the [CLS] embeddings of the test set before and after fine-tuning (colour = class, marker = source).")
    if has_llm and sil is not None:
        piv = sil.pivot(index="model", columns="stage", values="silhouette_by_label")
        txt = "; ".join(f"{m}: {piv.loc[m, 'before fine-tuning']:.2f} → {piv.loc[m, 'after fine-tuning']:.2f}" for m in piv.index)
        R.p("How the embeddings influenced the results. Before fine-tuning, the pre-trained embeddings separate the "
            "records mainly by source and by surface form, not by class. Fine-tuning reorganises the space so that "
            f"classes separate, as the silhouette scores show ({txt}). Figure 16 "
            "shows that the main embedding directions correlate with the most relevant raw features, i.e. the models "
            "re-discovered the ordinal meaning of the level words.")
        if emb_ex is not None:
            R.table(emb_ex, "One PM record traced from raw values to tokens and to its [CLS] embedding.", widths=[4.0, 12.2], font=8)
    else:
        R.p("Embedding interpretation. " + PENDING, pending=True)
    R.figure("18_embedding_feature_correlation", "Spearman correlation between the first five principal components of the best model's embeddings and the scaled features.")

    R.p("SHAP and LIME. ", bold_lead=None)
    d.paragraphs[-1].runs[0].bold = True
    R.figure("19_global_importance_ugransome", "UGRansome: global importance from SHAP, LIME and attention for each LLM (normalised).")
    R.figure("19_global_importance_pm", "Process Memory: global importance from SHAP, LIME and attention for each LLM (normalised).")
    R.figure("20_local_explanations", "Local SHAP and LIME explanations of one ransomware record per source (best model). Orange pushes towards Ransomware, teal towards Benign.")
    R.figure("21_xai_fidelity", "Deletion fidelity: drop in confidence after replacing the top-k features ranked by each method (higher = more faithful).")
    if has_llm and xq is not None and xg is not None:
        q = xq.groupby("method")[["fidelity_top1", "fidelity_top3", "stability_spearman", "seconds_per_instance"]].mean()
        agree = xq[xq["method"] == "SHAP"]["agreement_with_LIME"].mean()
        R.table(xq.drop(columns=[c for c in xq.columns if c.startswith("agreement")]).round(3),
                "Explanation quality per model, source and method.", font=7.5)
        gtop = {}
        for dd in ["UGRansome", "PM"]:
            gtop[dd] = xg[xg["source"] == dd].groupby("feature")["shap"].mean().sort_values(ascending=False).index[:3].tolist()
        R.p(f"Explanation quality. Averaged over models and sources, replacing the single top feature lowers the "
            f"model's confidence by {q.loc['SHAP', 'fidelity_top1']:.3f} for SHAP, {q.loc['LIME', 'fidelity_top1']:.3f} "
            f"for LIME and {q.loc['Attention', 'fidelity_top1']:.3f} for attention, versus "
            f"{q.loc['Random', 'fidelity_top1']:.3f} for a random ranking. Stability across random seeds is "
            f"{q.loc['SHAP', 'stability_spearman']:.2f} for SHAP and {q.loc['LIME', 'stability_spearman']:.2f} for LIME, "
            f"and SHAP needs {q.loc['SHAP', 'seconds_per_instance']:.2f} s per record against "
            f"{q.loc['LIME', 'seconds_per_instance']:.2f} s for LIME. The global SHAP and LIME rankings agree with a mean "
            f"Spearman correlation of {agree:.2f}. The most important features according to SHAP are "
            f"{', '.join(gtop['UGRansome'])} for UGRansome and {', '.join(gtop['PM'])} for PM. All three methods clearly beat a random ranking on UGRansome, "
            f"but on PM the confidence drops are small for every method (the models are already very confident there), "
            f"and for RoBERTa on PM no method is consistently better than random – a reminder that a plausible "
            f"explanation is not automatically a faithful one.")
    else:
        R.p("SHAP/LIME results and explanation-quality metrics (fidelity, stability, agreement, runtime). " + PENDING, pending=True)
    R.p("Final reflections on model performance. Removing leakage changed the problem from a trivial lookup to a "
        "realistic task, which is the only setting in which model comparisons and explanations are meaningful. "
        "Because the inputs are short structured sentences, the transformers do not have long natural-language "
        "context to exploit; their value lies in a single model that reads both sources, in ordinal level tokens "
        "that are human-readable, and in explanations that can be expressed in the analyst's own vocabulary.")

    # ---------------- 4 discussion & conclusion
    R.h("4. Discussion and Conclusion")
    R.h("4.1 Answers to the research questions", 2)
    rq1 = (f"RQ1 – Key features. Network side: {', '.join(top_u[:4])} (Random Forest) and {', '.join(mi_u[:3])} (mutual "
           f"information); memory side: {', '.join(top_p[:4])}. ")
    if has_llm and xg is not None:
        rq1 += f"SHAP on the fine-tuned LLMs confirms {', '.join(gtop['UGRansome'][:2])} and {', '.join(gtop['PM'][:2])}."
    else:
        rq1 += "[Compare with the SHAP ranking of the LLMs after the GPU run.]"
    R.bullets([
        rq1,
        "RQ2 – SHAP and LIME turn a 768-dimensional [CLS] decision into a ranked list of human-readable phrases such as "
        "'read write execute pages high'. SHAP gives additive, consistent attributions that sum to the prediction and "
        "aggregate into global importance; LIME gives a fast local surrogate. Measuring fidelity against a random "
        "ranking shows whether an explanation is trustworthy rather than merely plausible.",
        (f"RQ3 – Compared with traditional methods: the Random Forest remains a very strong, cheap baseline "
         f"(UGRansome {rf['UGRansome']['f1_macro']:.3f}, PM {rf['PM']['f1_macro']:.3f} macro-F1); K-NN reaches "
         f"{knn['UGRansome']['f1_macro']:.3f}/{knn['PM']['f1_macro']:.3f} and the GRU (RNN) "
         f"{gru['UGRansome']['f1_macro']:.3f}/{gru['PM']['f1_macro']:.3f}. ") +
        (f"The fine-tuned LLMs reach {llm[llm['dataset']=='UGRansome']['f1_macro'].min():.3f}–{llm[llm['dataset']=='UGRansome']['f1_macro'].max():.3f} "
         f"on UGRansome and {llm[llm['dataset']=='PM']['f1_macro'].min():.3f}–{llm[llm['dataset']=='PM']['f1_macro'].max():.3f} on PM (Table 7), "
         f"i.e. below the Random Forest and K-NN but above the linear models. Turning numbers into level words "
         f"throws away fine-grained values that the tree models use, and the short CPU training (2 epochs) limits "
         f"the transformers; their advantage is one model for both sources with explanations in readable phrases."
         if has_llm else "[Insert LLM comparison after the GPU run.]"),
        "RQ4 – Limitations of LIME vs SHAP: LIME depends on random perturbations and kernel width, so explanations of "
        "the same record vary between runs (lower stability, see Table 10); SHAP is more stable and theoretically grounded, "
        "but its cost grows with the number of coalitions and background records (here it was kept small, which "
        "made it faster than LIME), and both assume that features can be replaced independently, which ignores the correlations between "
        "privilege counts and can create unrealistic inputs. With transformers, both explain the input phrases, not the "
        "internal reasoning, and token-level SHAP on sub-words is hard to read – which is why this work explains whole "
        "feature phrases.",
        (f"RQ5 – AutoEncoder: compressing all inputs into 4 dimensions lowered performance (UGRansome macro-F1 "
         f"{ae_rf['UGRansome']['f1_macro']:.3f} vs {rf['UGRansome']['f1_macro']:.3f} for the Random Forest on raw "
         f"features; PM {ae_rf['PM']['f1_macro']:.3f} vs {rf['PM']['f1_macro']:.3f}) but improved the linear model on PM "
         f"({ae_lr['PM']['f1_macro']:.3f} vs {lr['PM']['f1_macro']:.3f}). The codes are also less interpretable: Figure "
         f"21 shows that each code mixes several inputs. Feature extraction is therefore useful for compression and "
         f"anomaly scoring, but not as a replacement for explainable raw features."),
    ])
    R.figure("11_autoencoder_code_correlation", "Correlation of the four AutoEncoder code dimensions with the most correlated input columns.")
    R.h("4.2 Practical relevance and recommendations for the NCF", 2)
    R.bullets([
        ("Proactive detection. ", "Deploy the dual-source model where flow records (NetFlow/IPFIX) and endpoint memory "
         "telemetry (EDR) are collected; the numerical-to-text encoder runs as a fixed, versioned preprocessing step. "
         "Keep the Random Forest as a fast first-line filter and use the transformer plus explanations for alerts that "
         "analysts must triage."),
        ("Forensic investigations. ", "Store the SHAP/LIME explanation with every alert: the phrase-level evidence (e.g. "
         "'read write execute pages very high', 'flag r') gives investigators a starting point and documents why the "
         "system acted."),
        ("Compliance. ", "GDPR Art. 5 and 25 require data minimisation and privacy by design – IP and Bitcoin addresses "
         "should be pseudonymised before training, and explanations must not leak personal data. Art. 22 restricts "
         "solely automated decisions with significant effects, so a human analyst should confirm high-impact actions. "
         "The NIS2 Directive (EU 2022/2555) requires risk-management measures, incident handling and reporting within "
         "24 h (early warning) and 72 h (incident notification); auditable explanations support these reports. As an "
         "EEA member, Norway applies the GDPR, and NIS2 is expected to apply through the EEA Agreement; firms serving EU "
         "clients should align with it now. The EU AI Act (Regulation 2024/1689) adds transparency and logging "
         "expectations for AI systems used in security contexts."),
        ("Operations. ", "Monitor data drift on the level-token distributions, retrain periodically, track macro-F1 and "
         "the false-positive rate (analyst workload) rather than accuracy, and re-check that no new leakage fields enter "
         "the feature set."),
    ])
    R.h("4.3 Key findings, limitations and possible improvements", 2)
    R.bullets([
        "Both supplied datasets contain fields that encode the label (UGRansome 'threats', PM 'category'/'family'); "
        "removing them is essential for honest evaluation.",
        "PM is heavily duplicated: only 1,861 of 10,186 records are unique and consistent, and benign processes are "
        "rare, so PM results have wide uncertainty.",
        "Random splits may place records of the same ransomware family in train and test; a family-wise or time-based "
        "split would better measure zero-day generalisation.",
        f"Only {int(rs['epochs'])} epochs and one random seed were used per transformer because of compute limits; repeated runs with "
        "confidence intervals and hyper-parameter search would strengthen the comparison.",
        "The two datasets are not linked record-by-record, so the dual-source model learns from both sources but never "
        "sees a host's network and memory evidence together; joint collection would enable true multi-modal fusion.",
        f"Kernel SHAP ({int(rs['shap_nsamples'])} coalitions, {int(rs['shap_background'])} background records) and LIME "
        f"({int(rs['lime_samples'])} samples) were run on {int(rs['explained_records'])} records per model and source; "
        "larger samples and attention-rollout or "
        "integrated-gradients methods could be added.",
    ])

    # ---------------- references
    R.h("References")
    refs = [
        "Breiman, L. (2001) 'Random forests', Machine Learning, 45(1), pp. 5–32.",
        "Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H. and Bengio, Y. (2014) 'Learning phrase representations using RNN encoder–decoder for statistical machine translation', in Proceedings of EMNLP 2014, pp. 1724–1734.",
        "Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019) 'BERT: Pre-training of deep bidirectional transformers for language understanding', in Proceedings of NAACL-HLT 2019, pp. 4171–4186.",
        "European Parliament and Council of the European Union (2016) Regulation (EU) 2016/679 (General Data Protection Regulation). Official Journal of the European Union, L 119, pp. 1–88.",
        "European Parliament and Council of the European Union (2022) Directive (EU) 2022/2555 on measures for a high common level of cybersecurity across the Union (NIS2 Directive). Official Journal of the European Union, L 333, pp. 80–152.",
        "European Parliament and Council of the European Union (2024) Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union, L series, 12 July.",
        "He, P., Liu, X., Gao, J. and Chen, W. (2021) 'DeBERTa: Decoding-enhanced BERT with disentangled attention', in International Conference on Learning Representations (ICLR 2021).",
        "He, P., Gao, J. and Chen, W. (2023) 'DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing', in International Conference on Learning Representations (ICLR 2023).",
        "Hinton, G.E. and Salakhutdinov, R.R. (2006) 'Reducing the dimensionality of data with neural networks', Science, 313(5786), pp. 504–507.",
        "Jain, S. and Wallace, B.C. (2019) 'Attention is not explanation', in Proceedings of NAACL-HLT 2019, pp. 3543–3556.",
        "Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data mining: Formulation, detection, and avoidance', ACM Transactions on Knowledge Discovery from Data, 6(4), pp. 1–21.",
        "Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L. and Stoyanov, V. (2019) 'RoBERTa: A robustly optimized BERT pretraining approach', arXiv preprint arXiv:1907.11692.",
        "Loshchilov, I. and Hutter, F. (2019) 'Decoupled weight decay regularization', in International Conference on Learning Representations (ICLR 2019).",
        "Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', in Advances in Neural Information Processing Systems 30, pp. 4765–4774.",
        "Nkongolo, M., van Deventer, J.P. and Kasongo, S.M. (2021) 'UGRansome1819: A novel dataset for anomaly detection and zero-day threats', Information, 12(10), 405.",
        "Pedregosa, F. et al. (2011) 'Scikit-learn: Machine learning in Python', Journal of Machine Learning Research, 12, pp. 2825–2830.",
        "Ribeiro, M.T., Singh, S. and Guestrin, C. (2016) '\"Why should I trust you?\": Explaining the predictions of any classifier', in Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1135–1144.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł. and Polosukhin, I. (2017) 'Attention is all you need', in Advances in Neural Information Processing Systems 30, pp. 5998–6008.",
        "Wolf, T. et al. (2020) 'Transformers: State-of-the-art natural language processing', in Proceedings of EMNLP 2020: System Demonstrations, pp. 38–45.",
        "Yeo, I.-K. and Johnson, R.A. (2000) 'A new family of power transformations to improve normality or symmetry', Biometrika, 87(4), pp. 954–959.",
        "[Add: Process Memory (PM) dataset source as provided on ClickUP/Kaggle.]",
    ]
    for ref in refs:
        para = d.add_paragraph(ref)
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)

    # ---------------- appendices
    R.h("Appendix A – Code listing")
    R.p("The complete, commented code is in notebooks/AMLF_ransomware_LLM_XAI.ipynb (identical to "
        "notebooks/amlf_pipeline.py). A line-by-line explanation of every code line is provided in "
        "docs/AMLF_code_explained_line_by_line.docx. Code and outputs are reproducible with seed 42.")
    R.h("Appendix B – Additional plots", 1)
    R.figure("14_llm_confusion_matrices", "Confusion matrices of the fine-tuned LLMs on both test sets.")
    R.figure("16_token_attention_maps", "Token-by-token last-layer attention maps for one ransomware record per source.")
    R.figure("23_model_comparison", "Test macro-F1 and ROC-AUC of every model on both datasets.")

    OUT.parent.mkdir(exist_ok=True)
    d.save(OUT)
    print("wrote", OUT, "| LLM results included:", has_llm)


if __name__ == "__main__":
    build()
