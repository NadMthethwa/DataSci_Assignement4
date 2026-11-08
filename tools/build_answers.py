"""Build docs/AMLF_Answers_to_Assignment_Questions.docx: an answer to every question/task in the brief, with evidence
taken from outputs/tables and a blank box under each answer for the student's own analysis."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
OUT = ROOT / "docs" / "AMLF_Answers_to_Assignment_Questions.docx"

res = pd.read_csv(T / "12_all_results.csv")
llm_info = pd.read_csv(T / "10_llm_training_summary.csv")
sil = pd.read_csv(T / "14_embedding_silhouette.csv")
xq = pd.read_csv(T / "17_xai_quality.csv")
xg = pd.read_csv(T / "16_xai_global_importance.csv")
att = pd.read_csv(T / "13_feature_attention.csv")
rel = pd.read_csv(T / "06_feature_relevance.csv")
skew = pd.read_csv(T / "05_skewness_transforms.csv")
hist = pd.read_csv(T / "11_llm_epoch_history.csv")


def r(model, ds, col="f1_macro"):
    return res[(res["model"] == model) & (res["dataset"] == ds)][col].iloc[0]


def top(df, ds, col, n=3, src="source"):
    return df[df[src] == ds].groupby("feature")[col].mean().sort_values(ascending=False).index[:n].tolist()


q = xq.groupby("method")[["fidelity_top1", "stability_spearman", "seconds_per_instance"]].mean()
q_src = xq.groupby(["source", "method"])["fidelity_top1"].mean().unstack()
agree = xq[xq["method"] == "SHAP"]["agreement_with_LIME"].mean()
agree_pm_rob = xq[(xq["method"] == "SHAP") & (xq["model"] == "RoBERTa") & (xq["source"] == "PM")]["agreement_with_LIME"].iloc[0]
shap_u, shap_p = top(xg, "UGRansome", "shap"), top(xg, "PM", "shap")
lime_u, lime_p = top(xg, "UGRansome", "lime"), top(xg, "PM", "lime")
att_u, att_p = top(att, "UGRansome", "attention"), top(att, "PM", "attention")
rel_cols = [c for c in rel.columns if c not in ("dataset", "feature")]
rf_col = next(c for c in rel_cols if "forest" in c.lower() or c.lower().startswith("rf"))
mi_col = next(c for c in rel_cols if "mutual" in c.lower() or c.lower().startswith("mi"))
rf_u = rel[rel["dataset"] == "UGRansome"].sort_values(rf_col, ascending=False)["feature"].tolist()[:4]
rf_p = rel[rel["dataset"] == "PM"].sort_values(rf_col, ascending=False)["feature"].tolist()[:4]
mi_u = rel[rel["dataset"] == "UGRansome"].sort_values(mi_col, ascending=False)["feature"].tolist()[:3]
silp = sil.pivot(index="model", columns="stage", values="silhouette_by_label")
llms = ["BERT (fine-tuned)", "RoBERTa (fine-tuned)", "DeBERTa (fine-tuned)"]
mins = {m: llm_info.set_index("model").loc[m, "train_time_s"] / 60 for m in llm_info["model"]}

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)


def p(text, bold=False, italic=False, size=None, colour=None):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold, run.italic = bold, italic
    if size:
        run.font.size = Pt(size)
    if colour:
        run.font.color.rgb = RGBColor(*colour)
    return para


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def table(header, rows, font=9.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, header):
        c.text = h
    for row in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = v if isinstance(v, str) else f"{v:.3f}"
    for row in t.rows:
        for c in row.cells:
            for para in c.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(font)
    doc.add_paragraph()


def own_box():
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    cell = t.rows[0].cells[0]
    props = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "FFF8E1")
    props.append(shd)
    run = cell.paragraphs[0].add_run("Your own analysis: (Do you agree? What surprised you? What would you change?)")
    run.italic, run.font.size = True, Pt(9.5)
    run.font.color.rgb = RGBColor(0x7F, 0x60, 0x00)
    for _ in range(4):
        cell.add_paragraph()
    doc.add_paragraph()


def answer(question, ans, evidence=None, where=None, extra=None):
    doc.add_heading(question, 2)
    p("Answer", bold=True)
    if isinstance(ans, list):
        bullets(ans)
    else:
        p(ans)
    if extra:
        extra()
    if evidence:
        p("Evidence", bold=True)
        bullets(evidence)
    if where:
        p("Where to find it: " + where, italic=True, size=9.5, colour=(0x40, 0x40, 0x40))
    own_box()


# ------------------------------------------------------------------ title
doc.add_heading("AMLF Ransomware Detection – Answers to Every Question in the Brief", 0)
p("This document answers every question and task in Assignment 4 using the results of the notebook "
  "AMLF_ransomware_LLM_XAI.ipynb. For each item it gives the answer, the evidence (numbers, figures and tables from "
  "the report draft) and an empty box for your own analysis. The brief penalises AI-written text, so read each answer, "
  "check it against the figures, and write the final wording yourself.")
p("Figure and table numbers refer to AMLF_Report_Draft.docx.", italic=True, size=9.5)
p("Contents", bold=True)
bullets(["Part A – Primary research question", "Part B – Sub-research questions 1–5",
         "Part C – Mission tasks 1–5 (incl. GDPR / NIS2)", "Part D – Report objectives",
         "Part E – Key deliverables", "Part F – Specific tasks the brief asks you to discuss",
         "Part G – Checklist: every requirement and where it is answered"])

# ------------------------------------------------------------------ A
doc.add_heading("Part A – Primary research question", 1)
answer(
    "How can XAI and LLMs be integrated to improve the interpretability of ransomware classification?",
    ["Step 1 – numbers become words: every numerical feature is cut into quantile bins learned on the training split "
     "and replaced by a level word (zero, very low … very high), so a record becomes a readable sentence such as "
     "'read write execute pages high | read pages low'.",
     "Step 2 – one model reads both sources: each record is a sentence pair – memory (PM) tokens in segment A, network "
     "(UGRansome) tokens in segment B, 'none' for the missing side – exactly the E_A/E_B design in Figure 3 of the brief. "
     "BERT, RoBERTa and DeBERTa are fine-tuned on these pairs; the [CLS] embedding feeds the Benign/Ransomware head.",
     "Step 3 – explain in the analyst's vocabulary: SHAP and LIME are applied to whole feature phrases (not sub-word "
     "tokens), so an explanation reads 'address and flag pushed this record towards Ransomware'. Attention weights "
     "give a third, model-internal view.",
     "Step 4 – check the explanations: fidelity (deletion test against a random ranking), stability (two random seeds), "
     "agreement between SHAP, LIME and attention, and runtime. Only explanations that pass these tests should be trusted.",
     "Conclusion: integration improves interpretability mainly because the LLM input is already human-readable and SHAP/LIME "
     "translate a 768-dimensional decision into a few verified phrases. It did not improve raw accuracy over the Random "
     "Forest in this run."],
    evidence=[f"Fine-tuning made the classes separable: silhouette before → after = "
              + "; ".join(f"{m} {silp.loc[m, 'before fine-tuning']:.2f} → {silp.loc[m, 'after fine-tuning']:.2f}" for m in silp.index) + ".",
              f"Replacing the top feature lowers confidence by {q.loc['SHAP', 'fidelity_top1']:.3f} (SHAP) and "
              f"{q.loc['LIME', 'fidelity_top1']:.3f} (LIME) vs {q.loc['Random', 'fidelity_top1']:.3f} for a random ranking."],
    where="Figure 1 (framework), Section 2.5, Figures 14–20, Table 10.")

# ------------------------------------------------------------------ B
doc.add_heading("Part B – Sub-research questions", 1)
answer(
    "RQ1. What are the key features from UGRansome and PM crucial for ransomware classification?",
    [f"UGRansome: the malicious address fields ({', '.join(f for f in ['address', 'seed_address'])}), the TCP flag and the "
     f"ransomware family dominate. SHAP on the LLMs ranks {', '.join(shap_u)} highest; the Random Forest ranks "
     f"{', '.join(rf_u)}; mutual information ranks {', '.join(mi_u)}. Protocol, IP class and port carry almost no information.",
     f"PM: the page-privilege counts. SHAP ranks {', '.join(shap_p)} highest; the Random Forest ranks {', '.join(rf_p)}. "
     "rwxc is nearly irrelevant because 89% of its values are zero.",
     "Leakage is part of the answer: UGRansome 'threats' and PM 'category'/'family' reveal the label perfectly "
     "(purity 1.0) and were removed – with them every model scores ~100% but learns nothing transferable."],
    extra=lambda: table(["Dataset", "Random Forest", "SHAP (LLMs)", "LIME (LLMs)", "Attention (LLMs)"],
                        [["UGRansome", ", ".join(rf_u[:3]), ", ".join(shap_u), ", ".join(lime_u), ", ".join(att_u)],
                         ["PM", ", ".join(rf_p[:3]), ", ".join(shap_p), ", ".join(lime_p), ", ".join(att_p)]]),
    where="Table 1, Figure 3 (leakage), Figure 5 (relevance), Figures 17–18 (SHAP/LIME), Figure 14 (attention).")

answer(
    "RQ2. How do XAI techniques like LIME and SHAP improve the interpretability of ransomware classification models?",
    ["They turn an opaque decision into a short ranked list of readable phrases – per record (local, Figure 19) and "
     "for the whole dataset (global, Figures 17–18).",
     f"SHAP: Shapley values add up exactly to the prediction, so local explanations can be averaged into global "
     f"importance; very stable (rank correlation between two seeds {q.loc['SHAP', 'stability_spearman']:.2f}).",
     f"LIME: fits a simple local linear model, easy to explain to an analyst, but less stable "
     f"({q.loc['LIME', 'stability_spearman']:.2f}).",
     f"They are faithful: replacing the single top feature lowers the model's confidence by "
     f"{q.loc['SHAP', 'fidelity_top1']:.3f} (SHAP), {q.loc['LIME', 'fidelity_top1']:.3f} (LIME), "
     f"{q.loc['Attention', 'fidelity_top1']:.3f} (attention) vs {q.loc['Random', 'fidelity_top1']:.3f} (random).",
     f"Cross-checking: SHAP and LIME rankings agree with a mean Spearman correlation of {agree:.2f}; where both agree "
     "the analyst can trust the explanation more. They also expose when attention is misleading (attention ≠ explanation)."],
    where="Figures 17–20, Table 10, Section 3.3.")

answer(
    "RQ3. How does the proposed LLM-XAI framework perform compared to traditional methods (K-NN, RL, RNN)?",
    ["The fine-tuned LLMs beat the linear models but not the Random Forest, K-NN or (on UGRansome) the GRU (RNN). "
     "On PM all three LLMs beat the RNN.",
     "Reasons: binning numbers into words throws away fine-grained values that tree models use; inputs are short "
     "structured sentences, not natural language; and training ran on a CPU for only 2 epochs while the validation "
     "loss was still falling.",
     f"Cost: fine-tuning took {min(mins.values()):.0f}–{max(mins.values()):.0f} minutes per model vs about 1 second "
     "for the Random Forest.",
     "What the LLM adds: one model for both data sources and explanations in readable phrases.",
     "Reinforcement Learning was NOT implemented – detection here is a one-shot supervised decision with no sequential "
     "reward. State this honestly as a limitation; do not claim an RL result."],
    extra=lambda: table(["Model", "UGR macro-F1", "UGR ROC-AUC", "PM macro-F1", "PM ROC-AUC"],
                        [[m, r(m, "UGRansome"), r(m, "UGRansome", "roc_auc"), r(m, "PM"), r(m, "PM", "roc_auc")]
                         for m in ["Random Forest", "K-Nearest Neighbours", "GRU (RNN)", *llms, "Logistic Regression"]]),
    where="Table 7, Table 8, Figure 13 (ROC), Figure 24 (comparison).")

answer(
    "RQ4. What are the limitations of applying XAI techniques (LIME vs SHAP) to ransomware classification using LLMs?",
    [f"LIME: random perturbations make results change between runs (stability {q.loc['LIME', 'stability_spearman']:.2f}); "
     "results depend on the kernel width and number of samples.",
     f"SHAP: stable, but its cost grows with the number of coalitions and background records. It was faster here "
     f"({q.loc['SHAP', 'seconds_per_instance']:.1f} s vs {q.loc['LIME', 'seconds_per_instance']:.1f} s per record) only "
     "because its sample size was kept small on the CPU.",
     "Both replace features independently, ignoring correlations (e.g. between privilege counts), which can create "
     "unrealistic records.",
     "Both explain the input phrases, not the transformer's internal reasoning; token-level SHAP on sub-words is hard to read.",
     f"Weak on PM: the models are already very confident, so confidence drops are small for every method (top-1 drop "
     f"SHAP {q_src.loc['PM', 'SHAP']:.3f} vs random {q_src.loc['PM', 'Random']:.3f}); for RoBERTa on PM no method beat a "
     f"random ranking and SHAP/LIME barely agreed ({agree_pm_rob:.2f}). A plausible explanation is not automatically "
     "a faithful one.",
     "Runtime: several seconds to almost a minute per record on a CPU – too slow to explain every alert in real time; "
     "explain only high-severity alerts or use a GPU."],
    where="Table 10, Figure 20, Section 3.3, Section 4.3 (limitations).")

ae_rows = [[m, r(m, "UGRansome"), r(m, "PM"), r(m, "PM", "precision")]
           for m in ["Random Forest", "AutoEncoder + Random Forest", "Logistic Regression", "AutoEncoder + Logistic Regression"]]
answer(
    "RQ5. To what extent do feature extraction algorithms (e.g. AutoEncoder) enhance interpretability and precision?",
    ["The AutoEncoder compressed all inputs into a 4-dimensional code, used as features for Logistic Regression and Random Forest.",
     f"Precision: improved slightly on PM (Random Forest {r('Random Forest', 'PM', 'precision'):.3f} → "
     f"{r('AutoEncoder + Random Forest', 'PM', 'precision'):.3f}; Logistic Regression "
     f"{r('Logistic Regression', 'PM', 'precision'):.3f} → {r('AutoEncoder + Logistic Regression', 'PM', 'precision'):.3f}), "
     "i.e. slightly fewer false alarms.",
     "Overall macro-F1 fell, except for Logistic Regression on PM, where the non-linear code helped the linear model.",
     "Interpretability got worse: each code dimension mixes several inputs (Figure 21), so an analyst cannot say "
     "'flagged because of feature X'.",
     "Conclusion: useful for compression and anomaly scoring, but not a replacement for readable raw features."],
    extra=lambda: table(["Model", "UGR macro-F1", "PM macro-F1", "PM precision"], ae_rows),
    where="Table 7, Figure 21.")

# ------------------------------------------------------------------ C
doc.add_heading("Part C – Mission tasks", 1)
answer(
    "Mission 1. Model development – train and evaluate BERT, DeBERTa and RoBERTa on ransomware datasets.",
    ["All three were fine-tuned (bert-base-uncased, roberta-base, microsoft/deberta-v3-base) on the combined, "
     "cleaned UGRansome + PM training split (8,128 records), with validation for epoch selection and a held-out test set.",
     "Training: AdamW, learning rate 2e-5, linear warm-up, batch size 32, max length 128, gradient clipping, 2 epochs on CPU.",
     "Class imbalance: a group-balanced weighted loss so PM-benign, PM-ransomware, UGR-benign and UGR-ransomware count equally.",
     "Issue found and fixed: DeBERTa-v3 is stored in 16-bit precision and gave NaN losses on CPU; loading it in 32-bit fixed it."],
    evidence=[f"{row.model}: {row.parameters_millions:.0f} M parameters, {row.train_time_s / 60:.0f} min, best validation "
              f"macro-F1 {row.best_val_f1_macro:.3f}, test loss {row.test_loss:.3f}" for row in llm_info.itertuples()],
    where="Section 3.1, Table 8, Figure 12 (loss curves).")

answer(
    "Mission 2. Model enhancement – improve performance and interpretability using SHAP and LIME.",
    ["Interpretability: SHAP and LIME give local and global feature rankings in readable phrases (Part B, RQ2).",
     "Performance: the explanations show what the models rely on – e.g. that protocol, port and IP class are almost "
     "never used – which supports feature selection and a smaller, faster input. They also revealed that PM "
     "explanations are weak, pointing at where the models need improvement.",
     "Honest note: SHAP/LIME did not by themselves raise the F1 score in this run; their value is in trust, debugging "
     "and feature selection."],
    where="Figures 17–20, Table 10.")

answer(
    "Mission 3. Framework integration – a unified LLM-XAI framework balancing predictive power and explainability.",
    ["Single pipeline: audit → leakage removal & cleaning → split → skewness correction & scaling → numerical-to-text → "
     "dual-source LLM fine-tuning → attention / embedding analysis → SHAP & LIME with quality checks → comparison with baselines.",
     "Balance: the Random Forest is the most accurate; the LLM gives one model for both sources and analyst-readable "
     "explanations. A practical deployment can use the Random Forest for fast scoring and the LLM-XAI path for "
     "explaining flagged alerts."],
    where="Figure 1 (framework overview), notebook sections 1–12.")

answer(
    "Mission 4. Evaluation and reporting – compare models with metrics and evaluate explanation quality.",
    ["Model metrics: accuracy, precision, recall, F1, macro-F1, ROC-AUC, training and inference time, loss curves, "
     "attention weights and confusion matrices for all models.",
     "Explanation quality: fidelity (deletion test vs random), stability (two seeds), agreement (SHAP vs LIME vs "
     "attention) and runtime per record."],
    where="Table 7, Table 8, Table 10, Figures 12–14, 20, 22, 24.")

answer(
    "Mission 5. Practical relevance – deployment for proactive detection, forensics and compliance (GDPR, NIS2).",
    ["Proactive detection: score network flows and process-memory snapshots continuously; alert on high ransomware "
     "probability; refit the bins and scalers only when drift is detected.",
     "Forensic investigations: store the SHAP/LIME explanation with every alert so investigators see the evidence "
     "('read write execute pages very high', 'flag r') and why the system acted.",
     "GDPR: data minimisation and privacy by design (Art. 5 and 25) – pseudonymise IP and Bitcoin addresses; Art. 22 "
     "limits solely automated decisions with significant effects, so a human analyst confirms high-impact actions; "
     "explanations support the right to meaningful information about the logic involved.",
     "NIS2 (EU 2022/2555): requires risk-management measures and incident reporting (early warning within 24 h); "
     "explanations and logged evidence speed up and justify these reports. Norway applies GDPR as an EEA member."],
    where="Section 4.2 (recommendations).")

# ------------------------------------------------------------------ D
doc.add_heading("Part D – Report objectives", 1)
objectives = [
    ("Design a hybrid framework that transforms values into tokens (discretisation and binning).",
     "Zero-aware quantile binning learned on training data turns each value into a level word; records become "
     "sentence pairs (memory | network). See Section 2.5, Table 6, Figure 11."),
    ("Apply feature selection to find the most relevant features.",
     "Mutual information and Random Forest importance (Figure 5), confirmed by SHAP/LIME (Figures 17–18); leakage "
     "columns were removed (Table 1)."),
    ("Fine-tune transformer LLMs to enhance classification and generalisation.",
     "BERT, RoBERTa and DeBERTa fine-tuned on both datasets together (Section 3.1, Table 8)."),
    ("Evaluate with loss, attention weights, F1-score and other metrics.",
     "Figure 12 (loss), Figure 14 and 23 (attention), Table 7 (all metrics), Figure 13 (ROC)."),
    ("Use LIME and SHAP to interpret predictions and reveal feature contributions.",
     "Figures 17–20 and Table 10."),
    ("Compare ML and LLM performance.",
     "Table 7 and Figure 24: Random Forest best, LLMs above linear models (Part B, RQ3)."),
]
for obj, how in objectives:
    answer("Objective: " + obj, how)

# ------------------------------------------------------------------ E
doc.add_heading("Part E – Key deliverables", 1)
answer("Deliverable 1. LLM–XAI integration (BERT, RoBERTa, DeBERTa + SHAP and LIME).",
       "Done: all three models are explained with SHAP, LIME and attention on the same feature phrases and the "
       "explanations are quality-checked (Figures 17–20, Table 10).")
answer("Deliverable 2. Dual-source feature learning (network traffic + process memory).",
       "Done: one model is trained on both datasets with memory tokens in segment A and network tokens in segment B "
       "(E_A/E_B). Results are reported per source because the two datasets describe different records; they cannot "
       "be joined row by row.")
answer("Deliverable 3. Semantic modelling via LLMs (behavioural insights beyond traditional ML).",
       "Partly: the embeddings learned the order of the level words (Figure 16) and separate the classes after "
       "fine-tuning (Figure 15), and the explanations read as behaviour ('read write execute pages high'). But on "
       "these numerical datasets the LLMs did not beat the Random Forest, so the benefit is interpretability and "
       "a unified model rather than accuracy.")

# ------------------------------------------------------------------ F
doc.add_heading("Part F – Specific tasks the brief asks you to discuss", 1)
sk = skew[skew["chosen"] != "none"] if "chosen" in skew else skew
answer(
    "Skewness, normalisation and scaling – and the impact of this process in real life for the NCF.",
    ["Every numerical feature's training-set skewness was measured; features with |skew| > 0.5 were transformed with "
     "whichever of log1p, square root or Yeo-Johnson brought skew closest to 0 (Box-Cox needs positive values; "
     "Yeo-Johnson is its zero-safe version). All features were then Min-Max scaled to [0, 1].",
     "Impact for the NCF: unscaled, one heavy-tailed feature (rw up to 7,217 pages, usd up to 126,379) dominates "
     "distance-based detectors and destabilises training; after correction every feature counts on a comparable "
     "scale, thresholds are more stable over time and explanations are more meaningful. In operation the fitted "
     "transforms must be versioned and applied unchanged to live data, and refitted only when drift is detected.",
     "rwxc stays skewed because 89% of its values are zero – no monotonic transform can fix that."],
    extra=lambda: table(["Dataset", "Feature", "Transform", "Skew before", "Skew after"],
                        [[row["dataset"], row["feature"], row["chosen"], f"{row['skew_none']:.2f}",
                          f"{row['skew_' + row['chosen']]:.2f}"] for _, row in sk.iterrows()]),
    where="Table 5, Figures 8–10, Section 2.4.")

answer("Class imbalance – how was it addressed?",
       ["PM is 85% ransomware and UGRansome about 51%. The LLMs use a group-balanced weighted loss (each source × class "
        "group counts equally); classical models use balanced class weights; splits are stratified.",
        "Macro-F1 is used as the main metric because it does not let the majority class hide poor minority-class results."],
       where="Section 3.1, Figure 2.")

answer("Numerical embeddings and positional encodings – how are tokens mapped to dense vectors?",
       "Each token id is mapped to a learned 768-dimensional embedding; BERT adds a segment embedding (E_A memory, "
       "E_B network) and a positional embedding P_i; their sum enters the self-attention layers. RoBERTa and "
       "DeBERTa-v3 have no segment embeddings and rely on the separator tokens; DeBERTa uses relative positions "
       "(disentangled attention). The [CLS] output embedding feeds the classifier.",
       where="Section 2.2, Table 4, Table 9.")

answer("Loss function and attention weights – what do the plots show?",
       ["Loss: training loss falls fast in epoch 1 and then flattens; validation loss was still falling after epoch 2 "
        "for all three models, so more epochs (on a GPU) would likely help. No over-fitting was observed.",
        f"Attention: the [CLS] token attends most to {', '.join(att_u)} on UGRansome and {', '.join(att_p)} on PM. "
        "Attention agrees only partly with SHAP/LIME and scored lower on fidelity, so it is a window into the model, "
        "not a faithful explanation by itself (Jain and Wallace, 2019)."],
       evidence=[f"{row.model} epoch {row.epoch}: val loss {row.val_loss:.3f}, val macro-F1 {row.val_f1_macro:.3f}"
                 for row in hist.itertuples()] if {"epoch", "val_loss", "val_f1_macro"} <= set(hist.columns) else None,
       where="Figure 12, Figure 14, Figure 23.")

answer("How did the embeddings influence the results?",
       "Before fine-tuning the pre-trained embeddings group records by source, not by class (silhouette ≈ 0.02). "
       "Fine-tuning reorganises the space so the classes separate (silhouette 0.15–0.27, best for DeBERTa), and the main "
       "embedding directions correlate with the most relevant raw features – the models re-discovered the ordinal "
       "meaning of the level words. 16 PCA components of the embedding are included in the final CSV.",
       where="Figure 15, Figure 16, Table 9.")

# ------------------------------------------------------------------ G
doc.add_heading("Part G – Checklist: every requirement and where it is answered", 1)
checklist = [
    ("Introduction, dataset overview, purpose, report-structure graph", "Section 1, Figure 1"),
    ("Missing/unknown values, inconsistencies, cleaning code summary", "Section 2.1, Tables 1–3, Figure 2–3"),
    ("Feature categorisation table (numerical vs categorical)", "Table 2"),
    ("Embeddings & attention visualisations; sample before/after embeddings", "Section 2.2, Table 4, Figures 14–15, Table 9"),
    ("Basic statistics, embedded-feature correlations", "Section 2.3, Figure 4, Figure 16"),
    ("Summary of LIME and SHAP interpretability", "Section 3.3, Figures 17–20, Table 10"),
    ("Attention and loss analysis", "Figures 12, 14, 23"),
    ("At least 4 visualisations (histogram, bar, box, heatmap, triangular …)", "Figures 2–11"),
    ("Skewness plots before/after, Min-Max scaled variables in one graph, NCF impact", "Figures 8–10, Table 5, Section 2.4"),
    ("Preprocessing, encoding and dataset readiness", "Section 2.5, Table 6, Figure 11"),
    ("ML algorithms selected and reasons", "Section 3.1"),
    ("Accuracy, precision, recall, F1, computational time, ROC-AUC", "Table 7, Table 8"),
    ("ROC curve with analysis", "Figure 13"),
    ("How embeddings influenced results; reflections on performance", "Section 3.3"),
    ("Conclusion, limitations, improvements", "Section 4"),
    ("Recommendations for the NCF (incl. GDPR / NIS2)", "Section 4.2"),
    ("Appendices: code and extra plots", "Appendices A–C; notebook; code explained line by line"),
    ("Preprocessed CSV yourname_preprocessed_NCF_data.csv", "data/processed/Ndumiso_Mthethwa_preprocessed_NCF_data.csv"),
    ("Harvard references", "Reference list (add the PM dataset citation)"),
    ("Cover page: names, student number, course, instructor", "TO DO – fill in yourself"),
]
table(["Requirement in the brief", "Where it is answered"], checklist, font=9)

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print("wrote", OUT)
