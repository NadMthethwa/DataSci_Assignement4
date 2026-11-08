"""Build docs/AMLF_Answers_to_Assignment_Questions.docx: an answer to every question and task in the brief, with
evidence from outputs/tables, figure/table numbers taken from the report builder (so both documents always match),
the rubric category each answer serves, and a blank box under each answer for the student's own analysis."""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_report import build as build_report  # noqa: E402

T = ROOT / "outputs" / "tables"
OUT = ROOT / "docs" / "AMLF_Answers_to_Assignment_Questions.docx"
REFS = build_report(build_report({}).found).found


def F(*keys):
    nums = [str(REFS[("Figure", k)]) for k in keys]
    return ("Figure " if len(nums) == 1 else "Figures ") + ", ".join(nums)


def TB(*keys):
    nums = [str(REFS[("Table", k)]) for k in keys]
    return ("Table " if len(nums) == 1 else "Tables ") + ", ".join(nums)


res = pd.read_csv(T / "12_all_results.csv")
llm_info = pd.read_csv(T / "10_llm_training_summary.csv")
sil = pd.read_csv(T / "14_embedding_silhouette.csv")
xq = pd.read_csv(T / "17_xai_quality.csv")
xg = pd.read_csv(T / "16_xai_global_importance.csv")
att = pd.read_csv(T / "13_feature_attention.csv")
rel = pd.read_csv(T / "06_feature_relevance.csv")
skew = pd.read_csv(T / "05_skewness_transforms.csv")
hist = pd.read_csv(T / "11_llm_epoch_history.csv")
enh = pd.read_csv(T / "20_xai_enhancement.csv")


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
rf_u = rel[rel["dataset"] == "UGRansome"].sort_values("rf_importance", ascending=False)["feature"].tolist()[:4]
rf_p = rel[rel["dataset"] == "PM"].sort_values("rf_importance", ascending=False)["feature"].tolist()[:4]
mi_u = rel[rel["dataset"] == "UGRansome"].sort_values("mutual_information", ascending=False)["feature"].tolist()[:3]
silp = sil.pivot(index="model", columns="stage", values="silhouette_by_label")
LLMS = ["BERT (fine-tuned)", "RoBERTa (fine-tuned)", "DeBERTa (fine-tuned)"]
mins = (llm_info.set_index("model")["train_time_s"] / 60)
DQN, RF, KNN, GRU = "Deep Q-Network (RL)", "Random Forest", "K-Nearest Neighbours", "GRU (RNN)"
kept = enh[enh["input"] == "SHAP-selected features"].groupby("source")["features"].first()
alln = enh[enh["input"] == "all features"].groupby("source")["features"].first()
tok = enh.dropna(subset=["mean_tokens"]).pivot_table(index="source", columns="input", values="mean_tokens")
tok_cut = 1 - tok["SHAP-selected features"] / tok["all features"]
tm = enh.dropna(subset=["infer_time_s"]).pivot_table(index="source", columns="input", values="infer_time_s", aggfunc="sum")
time_cut = 1 - tm["SHAP-selected features"] / tm["all features"]
f1p = enh.pivot_table(index=["source", "model"], columns="input", values="f1_macro")
f1d = (f1p["SHAP-selected features"] - f1p["all features"])

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.0)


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


def table(header, rows, font=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, header):
        c.text = h
    for row in rows:
        for c, v in zip(t.add_row().cells, row):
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
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "FFF8E1")
    cell._tc.get_or_add_tcPr().append(shd)
    run = cell.paragraphs[0].add_run("Your own analysis: (Do you agree? What surprised you? What would you change?)")
    run.italic, run.font.size = True, Pt(9.5)
    run.font.color.rgb = RGBColor(0x7F, 0x60, 0x00)
    for _ in range(3):
        cell.add_paragraph()
    doc.add_paragraph()


def answer(question, ans, evidence=None, where=None, rubric=None, extra=None):
    doc.add_heading(question, 2)
    if rubric:
        p("Rubric: " + rubric, italic=True, size=9, colour=(0x1F, 0x3A, 0x5F))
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
        p("Where in the report: " + where, italic=True, size=9.5, colour=(0x40, 0x40, 0x40))
    own_box()


# ================================================================== title
doc.add_heading("AMLF Ransomware Detection – Answers to Every Question in the Brief", 0)
p("This document answers every question and task in Assignment 4 using the results of the notebook "
  "AMLF_ransomware_LLM_XAI.ipynb. Each item gives the rubric category it serves, the answer, the evidence and where "
  "it appears in AMLF_Report_Draft.docx (figure and table numbers match the report), followed by an empty box for "
  "your own analysis. The brief penalises AI-written text, so check each answer against the figures and write the "
  "final wording yourself.")
p("Contents", bold=True)
bullets(["Part A – Primary research question", "Part B – Sub-research questions 1–5",
         "Part C – Mission tasks 1–5 (incl. GDPR / NIS2)", "Part D – Report objectives",
         "Part E – Key deliverables", "Part F – Specific tasks the brief asks you to discuss",
         "Part G – Rubric self-assessment", "Part H – Checklist: every requirement and where it is answered"])

# ================================================================== A
doc.add_heading("Part A – Primary research question", 1)
answer(
    "How can XAI and LLMs be integrated to improve the interpretability of ransomware classification?",
    ["Step 1 – numbers become words: every numerical feature is cut into quantile bins learned on the training split "
     "and replaced by a level word (zero, very low … very high), so a record becomes a readable sentence such as "
     "'read write execute pages high | read pages low'.",
     "Step 2 – one model reads both sources: each record is a sentence pair – memory (PM) tokens in segment A, network "
     "(UGRansome) tokens in segment B, 'none' for the missing side – the E_A/E_B design in Figure 3 of the brief. BERT, "
     "RoBERTa and DeBERTa are fine-tuned on these pairs; the [CLS] embedding feeds the Benign/Ransomware head.",
     "Step 3 – explain in the analyst's vocabulary: SHAP and LIME are applied to whole feature phrases (not sub-word "
     "tokens), so an explanation reads 'family towerweb pushed this record towards Ransomware'. Attention gives a "
     "third, model-internal view.",
     "Step 4 – check the explanations: fidelity (deletion test against a random ranking), stability (two seeds), "
     "agreement (SHAP vs LIME vs attention) and runtime. Only explanations that pass are trusted.",
     "Step 5 – use the explanations: the SHAP ranking selects the features worth keeping, which shortens the LLM "
     "inputs and speeds up inference (XAI-guided enhancement).",
     "Conclusion: integration makes the decisions interpretable in the analyst's own vocabulary and lets XAI improve "
     "efficiency; it did not raise raw accuracy above the Random Forest."],
    evidence=["Fine-tuning made the classes separable: silhouette before → after = "
              + "; ".join(f"{m} {silp.loc[m, 'before fine-tuning']:.2f} → {silp.loc[m, 'after fine-tuning']:.2f}" for m in silp.index) + ".",
              f"Replacing the top feature lowers confidence by {q.loc['SHAP', 'fidelity_top1']:.3f} (SHAP) and "
              f"{q.loc['LIME', 'fidelity_top1']:.3f} (LIME) vs {q.loc['Random', 'fidelity_top1']:.3f} for a random ranking.",
              f"SHAP-guided pruning cut UGRansome input tokens by {tok_cut['UGRansome']:.0%}."],
    where=f"Section 1.3 ({TB('design')}), {F('00_framework_overview')}, Sections 2.2–2.3, Section 4.1.",
    rubric="Framework Design (15) – strong rationale for LLM–XAI integration.")

# ================================================================== B
doc.add_heading("Part B – Sub-research questions", 1)
answer(
    "RQ1. What are the key features from UGRansome and PM crucial for ransomware classification?",
    [f"UGRansome: the malicious address fields, the TCP flag and the ransomware family. SHAP on the LLMs ranks "
     f"{', '.join(shap_u)} highest; the Random Forest ranks {', '.join(rf_u)}; mutual information ranks {', '.join(mi_u)}. "
     "Protocol, IP class and port carry almost no information.",
     f"PM: the page-privilege counts. SHAP ranks {', '.join(shap_p)} highest; the Random Forest ranks {', '.join(rf_p)}. "
     "rwxc is nearly irrelevant because 89% of its values are zero.",
     "Leakage is part of the answer: UGRansome 'threats' and PM 'category'/'family' reveal the label perfectly "
     "(purity 1.0) and were removed – with them every model scores ~100% but learns nothing transferable."],
    extra=lambda: table(["Dataset", "Random Forest", "SHAP (LLMs)", "LIME (LLMs)", "Attention (LLMs)"],
                        [["UGRansome", ", ".join(rf_u[:3]), ", ".join(shap_u), ", ".join(lime_u), ", ".join(att_u)],
                         ["PM", ", ".join(rf_p[:3]), ", ".join(shap_p), ", ".join(lime_p), ", ".join(att_p)]]),
    where=f"{TB('leak')}, {F('02_leakage_columns', '09_feature_relevance', '19_global_importance_ugransome', '19_global_importance_pm', '15_feature_attention')}.",
    rubric="Comparative Analysis & Discussion (10).")

answer(
    "RQ2. How do XAI techniques like LIME and SHAP improve the interpretability of ransomware classification models?",
    [f"They turn an opaque decision into a short ranked list of readable phrases – per record (local, "
     f"{F('20_local_explanations')}) and for the whole dataset (global, {F('19_global_importance_ugransome', '19_global_importance_pm')}).",
     f"SHAP: Shapley values add up to the prediction, so local explanations aggregate into global importance; very "
     f"stable (rank correlation between two seeds {q.loc['SHAP', 'stability_spearman']:.2f}).",
     f"LIME: a simple local linear model, easy to explain to an analyst, but less stable ({q.loc['LIME', 'stability_spearman']:.2f}).",
     f"They are faithful: replacing the single top feature lowers confidence by {q.loc['SHAP', 'fidelity_top1']:.3f} "
     f"(SHAP), {q.loc['LIME', 'fidelity_top1']:.3f} (LIME), {q.loc['Attention', 'fidelity_top1']:.3f} (attention) vs "
     f"{q.loc['Random', 'fidelity_top1']:.3f} (random) – better than attention.",
     f"Cross-checking: SHAP and LIME rankings agree with a mean Spearman correlation of {agree:.2f}; on the local "
     "example they agree on the strongest evidence ('family towerweb') and disagree on weaker features.",
     f"They also improve the model: the SHAP ranking removed {alln['UGRansome'] - kept['UGRansome']} of "
     f"{alln['UGRansome']} UGRansome features, cutting tokens by {tok_cut['UGRansome']:.0%} and inference time by "
     f"{time_cut['UGRansome']:.0%}."],
    where=f"Sections 2.2–2.3, {F('20_local_explanations', '21_xai_fidelity')}, {TB('xq', 'enh')}.",
    rubric="XAI Integration (15) – clear interpretability insights with strong visualisations.")

answer(
    "RQ3. How does the proposed LLM-XAI framework perform compared to traditional methods (K-NN, RL, RNN)?",
    ["All three named methods were implemented on the same splits: K-NN, a bidirectional GRU (RNN) and a Deep "
     "Q-Network classifier (RL) whose class-dependent rewards handle imbalance (Lin, Chen and Qi, 2020).",
     "UGRansome: the LLMs (0.74–0.76 macro-F1) are below every non-linear baseline and only on a par with the linear models.",
     "PM: the LLMs (0.91–0.93) beat the linear models, the GRU and the DQN, but stay below the Random Forest and K-NN; "
     "they detect every ransomware process (recall 1.00) but flag about one benign process in four or five.",
     "Reasons: binning numbers into words discards fine detail; inputs are short structured sentences, not natural "
     "language; and training ran on a CPU for only 2 epochs while validation loss was still falling.",
     f"Cost: {mins.min():.0f}–{mins.max():.0f} minutes of fine-tuning per LLM vs about one second (Random Forest) "
     f"and {r(DQN, 'UGRansome', 'train_time_s'):.0f} s (DQN).",
     "What the LLM adds: one model for both sources and verified explanations in readable phrases."],
    extra=lambda: table(["Model", "UGR macro-F1", "UGR ROC-AUC", "PM macro-F1", "PM ROC-AUC"],
                        [[m, r(m, "UGRansome"), r(m, "UGRansome", "roc_auc"), r(m, "PM"), r(m, "PM", "roc_auc")]
                         for m in [RF, KNN, DQN, GRU, *LLMS, "Logistic Regression"]]),
    where=f"Section 3.2, {TB('results', 'cost')}, {F('13_roc_curves', '23_model_comparison')}, Section 4.1.",
    rubric="Evaluation (15) – compared with ML baselines; Comparative Analysis (10).")

answer(
    "RQ4. What are the limitations of applying XAI techniques (LIME vs SHAP) to ransomware classification using LLMs?",
    [f"LIME: random perturbations make results change between runs (stability {q.loc['LIME', 'stability_spearman']:.2f}); "
     "results depend on the kernel width and number of samples.",
     f"SHAP: stable, but its cost grows with coalitions and background records; it was faster here "
     f"({q.loc['SHAP', 'seconds_per_instance']:.1f} s vs {q.loc['LIME', 'seconds_per_instance']:.1f} s per record) only "
     "because its sample was kept small on the CPU.",
     "Both replace features independently, ignoring correlations (privilege counts correlate 0.80–0.98), which can "
     "create unrealistic records.",
     "Both explain the input phrases, not the transformer's internal reasoning; token-level SHAP on sub-words is hard to read.",
     f"Weak on PM: the models are already very confident, so confidence drops are small (top-1 drop SHAP "
     f"{q_src.loc['PM', 'SHAP']:.3f} vs random {q_src.loc['PM', 'Random']:.3f}); for RoBERTa on PM no method beat a "
     f"random ranking and SHAP/LIME barely agreed ({agree_pm_rob:.2f}).",
     "Runtime: several seconds to almost a minute per record on a CPU – too slow to explain every alert in real time."],
    where=f"{TB('xq')}, {F('21_xai_fidelity')}, Sections 2.3 and 4.1, Section 4.3 (limitations).",
    rubric="Comparative Analysis & Discussion (10) – critical discussion.")

answer(
    "RQ5. To what extent do feature extraction algorithms (e.g. AutoEncoder) enhance interpretability and precision?",
    ["The AutoEncoder compressed all inputs into a 4-dimensional code, used as features for Logistic Regression and Random Forest.",
     f"Precision: slightly higher on PM (Random Forest {r(RF, 'PM', 'precision'):.3f} → "
     f"{r('AutoEncoder + Random Forest', 'PM', 'precision'):.3f}; Logistic Regression "
     f"{r('Logistic Regression', 'PM', 'precision'):.3f} → {r('AutoEncoder + Logistic Regression', 'PM', 'precision'):.3f}).",
     "Macro-F1 fell, except for Logistic Regression on PM, where the non-linear code helped the linear model.",
     f"Interpretability got worse: each code mixes several inputs ({F('11_autoencoder_code_correlation')}).",
     "Conclusion: useful for compression and anomaly scoring, not as a replacement for readable raw features. "
     "Contrast: SHAP-based feature selection kept interpretability while shortening the input."],
    extra=lambda: table(["Model", "UGR macro-F1", "PM macro-F1", "PM precision"],
                        [[m, r(m, "UGRansome"), r(m, "PM"), r(m, "PM", "precision")]
                         for m in [RF, "AutoEncoder + Random Forest", "Logistic Regression", "AutoEncoder + Logistic Regression"]]),
    where=f"{TB('results')}, {F('11_autoencoder_code_correlation')}, Section 4.1.",
    rubric="Comparative Analysis & Discussion (10).")

# ================================================================== C
doc.add_heading("Part C – Mission tasks", 1)
answer(
    "Mission 1. Model development – train and evaluate BERT, DeBERTa and RoBERTa on ransomware datasets.",
    ["All three were fine-tuned (bert-base-uncased, roberta-base, microsoft/deberta-v3-base) on the combined, cleaned "
     "UGRansome + PM training split, with validation for epoch selection and a held-out test set.",
     "Training: AdamW, learning rate 2e-5, linear warm-up, batch size 32, max length 128, gradient clipping, 2 CPU epochs.",
     "Class imbalance: a group-balanced weighted loss (PM-benign, PM-ransomware, UGR-benign and UGR-ransomware count equally).",
     "Issue found and fixed: DeBERTa-v3 is stored in 16-bit precision and gave NaN losses on CPU; loading it in 32-bit fixed it."],
    evidence=[f"{row.model}: {row.parameters_millions:.0f} M parameters, {row.train_time_s / 60:.0f} min, best validation "
              f"macro-F1 {row.best_val_f1_macro:.3f}, test loss {row.test_loss:.3f}" for row in llm_info.itertuples()],
    where=f"Section 3.1, {TB('cost')}, {F('12_llm_loss_curves')}.",
    rubric="Model Implementation & Fine-Tuning (20) – training evidence.")

answer(
    "Mission 2. Model enhancement – improve performance and interpretability using SHAP and LIME.",
    ["Interpretability: SHAP and LIME give local and global rankings in readable phrases (RQ2).",
     f"Performance: the SHAP ranking was used to keep only the features carrying 90% of the importance "
     f"({kept['UGRansome']}/{alln['UGRansome']} UGRansome, {kept['PM']}/{alln['PM']} PM). The fine-tuned LLMs then "
     f"needed {tok_cut['UGRansome']:.0%} / {tok_cut['PM']:.0%} fewer tokens and {time_cut['UGRansome']:.0%} / "
     f"{time_cut['PM']:.0%} less inference time, with macro-F1 changes of "
     f"{f1d.loc['UGRansome'].drop('Random Forest (phrase codes)').min():+.3f} to {f1d.loc['UGRansome'].drop('Random Forest (phrase codes)').max():+.3f} (UGRansome) and "
     f"{f1d.loc['PM'].drop('Random Forest (phrase codes)').min():+.3f} to {f1d.loc['PM'].drop('Random Forest (phrase codes)').max():+.3f} (PM).",
     f"Control: a Random Forest retrained on the same selected features changes by "
     f"{f1d.loc[('UGRansome', 'Random Forest (phrase codes)')]:+.3f} (UGRansome) and "
     f"{f1d.loc[('PM', 'Random Forest (phrase codes)')]:+.3f} (PM).",
     "Honest note: XAI made the models cheaper and simpler; it did not raise their F1 score."],
    where=f"Section 3.2 (XAI-guided enhancement), {TB('enh')}; notebook Section 11.2.",
    rubric="XAI Integration (15); mission 2 of the brief.")

answer(
    "Mission 3. Framework integration – a unified LLM-XAI framework balancing predictive power and explainability.",
    ["Single pipeline: audit → leakage removal and cleaning → split → skewness correction and scaling → "
     "numerical-to-text → dual-source LLM fine-tuning → attention and embedding analysis → SHAP and LIME with quality "
     "checks → XAI-guided enhancement → comparison with baselines.",
     "Balance: the Random Forest is the most accurate; the LLM gives one model for both sources and analyst-readable "
     "explanations. Deployment: Random Forest for fast scoring, LLM-XAI path for explaining flagged alerts."],
    where=f"{F('00_framework_overview')}, {TB('design')}, notebook Sections 1–12.",
    rubric="Framework Design (15).")

answer(
    "Mission 4. Evaluation and reporting – compare models with metrics and evaluate explanation quality.",
    ["Model metrics: accuracy, precision, recall, F1, macro-F1, ROC-AUC, training and inference time, loss curves, "
     "attention weights and confusion matrices for all models.",
     "Explanation quality: fidelity (deletion test vs random), stability (two seeds), agreement (SHAP vs LIME vs "
     "attention) and runtime per record."],
    where=f"{TB('results', 'cost', 'xq')}, {F('12_llm_loss_curves', '13_roc_curves', '14_llm_confusion_matrices', '15_feature_attention', '21_xai_fidelity')}.",
    rubric="Evaluation (15).")

answer(
    "Mission 5. Practical relevance – deployment for proactive detection, forensics and compliance (GDPR, NIS2).",
    ["Proactive detection: score network flows and memory snapshots continuously; Random Forest as first-line filter, "
     "LLM + explanation for triage; SHAP-selected inputs keep it cheap; refit bins/scalers only when drift is detected.",
     "Forensic investigations: store the SHAP/LIME explanation with every alert as documented evidence.",
     "GDPR: data minimisation and privacy by design (Art. 5, 25) – pseudonymise IP and Bitcoin addresses; Art. 22 – a "
     "human analyst confirms high-impact automated decisions.",
     "NIS2 (EU 2022/2555): risk management and incident reporting (24 h early warning, 72 h notification); logged "
     "explanations speed up and justify reports. Norway applies the GDPR through the EEA Agreement."],
    where="Section 4.2.",
    rubric="Framework Design / Comparative Analysis – strong contextual insights.")

# ================================================================== D
doc.add_heading("Part D – Report objectives", 1)
for obj, how in [
    ("Design a hybrid framework that transforms values into tokens (discretisation and binning).",
     f"Zero-aware quantile binning turns each value into a level word; records become memory | network sentence pairs. "
     f"Section 2.5, {TB('edges')}, {F('10_level_ransomware_rate')}."),
    ("Apply feature selection to find the most relevant features.",
     f"Mutual information and Random Forest importance ({F('09_feature_relevance')}), SHAP-based selection ({TB('enh')}); "
     f"leakage columns removed ({TB('leak')})."),
    ("Fine-tune transformer LLMs to enhance classification and generalisation.",
     f"BERT, RoBERTa and DeBERTa fine-tuned on both datasets together (Section 3.1, {TB('cost')})."),
    ("Evaluate with loss, attention weights, F1-score and other metrics.",
     f"{F('12_llm_loss_curves', '15_feature_attention', '13_roc_curves')}, {TB('results')}."),
    ("Use LIME and SHAP to interpret predictions and reveal feature contributions.",
     f"{F('19_global_importance_ugransome', '19_global_importance_pm', '20_local_explanations', '21_xai_fidelity')}, {TB('xq')}."),
    ("Compare ML and LLM performance.",
     f"{TB('results')} and {F('23_model_comparison')}: Random Forest best; LLMs strong on PM, weaker on UGRansome (RQ3)."),
]:
    answer("Objective: " + obj, how)

# ================================================================== E
doc.add_heading("Part E – Key deliverables", 1)
answer("Deliverable 1. LLM–XAI integration (BERT, RoBERTa, DeBERTa + SHAP and LIME).",
       f"Done: all three models are explained with SHAP, LIME and attention on the same phrases, the explanations are "
       f"quality-checked and used to prune the input ({F('19_global_importance_ugransome', '20_local_explanations', '21_xai_fidelity')}, {TB('xq', 'enh')}).")
answer("Deliverable 2. Dual-source feature learning (network traffic + process memory).",
       "Done: one model per architecture is trained on both datasets with memory tokens in segment A and network tokens "
       "in segment B (E_A/E_B). Results are reported per source because the datasets describe different records and "
       "cannot be joined row by row.")
answer("Deliverable 3. Semantic modelling via LLMs (behavioural insights beyond traditional ML).",
       f"Partly: the embeddings learned the order of the level words ({F('18_embedding_feature_correlation')}) and "
       f"separate the classes after fine-tuning ({F('17_embeddings_before_after')}), and explanations read as behaviour "
       "('read write execute pages high'). On these numerical datasets the LLMs did not beat the Random Forest, so the "
       "benefit is interpretability and a unified model rather than accuracy.")

# ================================================================== F
doc.add_heading("Part F – Specific tasks the brief asks you to discuss", 1)
sk = skew[skew["chosen"] != "none"]
answer(
    "Skewness, normalisation and scaling – and the impact of this process in real life for the NCF.",
    ["Every numerical feature's training-set skewness was measured; features with |skew| > 0.5 were transformed with "
     "whichever of log1p, square root or Yeo-Johnson brought skew closest to 0 (Box-Cox needs positive values; "
     "Yeo-Johnson is its zero-safe version). All features were then Min-Max scaled to [0, 1].",
     "Impact for the NCF: unscaled, one heavy-tailed feature (rw up to 7,217 pages, usd up to 126,379) dominates "
     "distance-based detectors and destabilises training; after correction every feature counts on a comparable "
     "scale, thresholds stay stable over time and explanations are more meaningful. Fitted transforms must be "
     "versioned, applied unchanged to live data and refitted only on drift.",
     "rwxc stays skewed because 89% of its values are zero – no monotonic transform can fix that."],
    extra=lambda: table(["Dataset", "Feature", "Transform", "Skew before", "Skew after"],
                        [[row["dataset"], row["feature"], row["chosen"], f"{row['skew_none']:.2f}",
                          f"{row['skew_' + row['chosen']]:.2f}"] for _, row in sk.iterrows()]),
    where=f"Section 2.4, {TB('skew')}, {F('06_ugr_skewness', '07_pm_skewness', '08_all_scaled_features')}.",
    rubric="Processing & Numerical-to-Text (10); Visualisations (10).")
answer("Class imbalance – how was it addressed?",
       ["PM is 85% ransomware and UGRansome about 51%. The LLMs use a group-balanced weighted loss; classical models use "
        "balanced class weights; the DQN uses class-dependent rewards; all splits are stratified.",
        "Macro-F1 is the main metric because it does not let the majority class hide poor minority-class results."],
       where=f"Section 3.1, {F('01_class_balance')}.", rubric="Model Implementation (20).")
answer("Numerical embeddings and positional encodings – how are tokens mapped to dense vectors?",
       "Each token id is mapped to a learned 768-dimensional embedding; BERT adds a segment embedding (E_A memory, E_B "
       "network) and a positional embedding P_i, and their sum enters the self-attention layers. RoBERTa and DeBERTa-v3 "
       "have no segment embeddings and rely on separator tokens; DeBERTa uses relative positions. The [CLS] output "
       "embedding feeds the classifier.",
       where=f"Sections 2.2 and 2.5, {TB('examples', 'emb_ex')}.", rubric="Processing & Numerical-to-Text (10).")
answer("Loss function and attention weights – what do the plots show?",
       ["Loss: training loss falls fast in epoch 1, then flattens; validation loss still fell in the last epoch for all "
        "three models, so there is no over-fitting and more epochs would likely help.",
        f"Attention: the [CLS] token attends most to {', '.join(att_u)} on UGRansome and {', '.join(att_p)} on PM. "
        "Attention is the least faithful ranking, so it is a window into the model, not an explanation by itself "
        "(Jain and Wallace, 2019)."],
       evidence=[f"{row.model} epoch {row.epoch}: val loss {row.val_loss:.3f}, val macro-F1 {row.val_f1_macro:.3f}"
                 for row in hist.itertuples()],
       where=f"Section 2.3, {F('12_llm_loss_curves', '15_feature_attention', '16_token_attention_maps')}.",
       rubric="Evaluation (15); Visualisations (10).")
answer("How did the embeddings influence the results?",
       "Binning makes records in the same bins identical to the LLM, which hides fine distinctions and explains most of "
       "the accuracy gap on UGRansome. The pre-trained embeddings of the level words already carry order, so fine-tuning "
       "aligned them with the label: silhouette rose from ≈0.02 to 0.15–0.27 (best for DeBERTa) and embedding "
       "components correlate with the most relevant raw features (e.g. −0.83 with r on PM).",
       where=f"Section 3.3, {F('17_embeddings_before_after', '18_embedding_feature_correlation')}.",
       rubric="Comparative Analysis & Discussion (10).")

# ================================================================== G
doc.add_heading("Part G – Rubric self-assessment", 1)
p("How the report addresses each rubric category, and what you should check before submitting.")
table(["Category (marks)", "What the 'Excellent' band asks", "How the report meets it", "Check before submitting"], [
    ["Framework Design (15)", "Problem framing, strong rationale, well-motivated design",
     f"Section 1, design-rationale {TB('design')}, framework {F('00_framework_overview')}",
     "Explain the rationale in your own words"],
    ["Processing & Numerical-to-Text (10)", "Discretisation, binning, tokenisation, embeddings, encoding for both datasets",
     f"Sections 2.1, 2.4, 2.5; {TB('examples', 'emb_ex', 'edges')}", "Be able to explain zero-aware binning"],
    ["Model Implementation & Fine-Tuning (20)", "All three LLMs correctly fine-tuned with training evidence",
     f"Section 3.1, {TB('cost')}, {F('12_llm_loss_curves')}", "Mention the CPU limit honestly"],
    ["XAI Integration (15)", "SHAP and LIME integrated, clear insights, strong visualisations",
     f"{F('19_global_importance_ugransome', '19_global_importance_pm', '20_local_explanations', '21_xai_fidelity')}, {TB('xq', 'enh')}",
     "Interpret one local explanation yourself"],
    ["Evaluation (15)", "Loss, accuracy, precision, recall, F1, ROC-AUC, cost, attention; compared with ML baselines",
     f"{TB('results', 'cost')}, {F('13_roc_curves', '14_llm_confusion_matrices')}", "–"],
    ["Visualisations & Communication (10)", "Loss curves, attention maps, SHAP/LIME importance; clear structure",
     "All figures captioned with what they reveal", "Update fields (Ctrl+A, F9); check legibility"],
    ["Comparative Analysis & Discussion (10)", "Critical discussion answering the research questions",
     "Section 4.1 (all RQs incl. RL), Section 3.3", "Add your own critical view"],
    ["Report Quality & Academic Rigor (5)", "Structured, coherent, correct references, academic tone",
     "Brief's structure followed; Harvard references incl. both datasets", "Fill in cover details; proofread"],
], font=8)

# ================================================================== H
doc.add_heading("Part H – Checklist: every requirement and where it is answered", 1)
table(["Requirement in the brief", "Where it is answered"], [
    ("Introduction, dataset overview (with references), purpose, report-structure graph", f"Section 1, {F('00_framework_overview')}"),
    ("Missing/unknown values, inconsistencies, cleaning code summary, cleaned overview", f"Section 2.1, {TB('leak', 'feats', 'splits')}"),
    ("Feature categorisation table (numerical vs categorical)", TB("feats")),
    ("Embeddings and attention visualisations; LIME and SHAP results; sample before/after embeddings",
     f"Section 2.2, {TB('examples', 'emb_ex')}, {F('17_embeddings_before_after', '15_feature_attention', '20_local_explanations')}"),
    ("Basic statistics: embedded-feature correlations, LIME/SHAP summary, attention and loss analysis",
     f"Section 2.3, {F('03_triangular_correlation', '18_embedding_feature_correlation', '21_xai_fidelity', '12_llm_loss_curves')}, {TB('xq')}"),
    ("At least 4 visualisations with RQ insights", f"Section 2.4, {F('04_ugr_rate_by_category', '05_pm_boxplots_by_class')} and others"),
    ("Skewness plots before/after, all scaled variables in one graph, NCF impact",
     f"Section 2.4, {TB('skew')}, {F('06_ugr_skewness', '07_pm_skewness', '08_all_scaled_features')}"),
    ("Preprocessing, encoding and dataset readiness", f"Section 2.5, {TB('edges')}, {F('10_level_ransomware_rate')}"),
    ("ML algorithms selected and reasons (incl. K-NN, RL, RNN)", "Section 3.1"),
    ("Accuracy, precision, recall, F1, computational time, ROC-AUC, attention, loss", f"Section 3.2, {TB('results', 'cost')}"),
    ("ROC curve with analysis", f"{F('13_roc_curves')}, Section 3.2"),
    ("How embeddings influenced results; final reflections", "Section 3.3"),
    ("Recap of key findings; limitations and improvements", "Sections 4.1 and 4.3"),
    ("Key findings and recommendations for the NCF (incl. GDPR / NIS2)", "Section 4.2"),
    ("Appendices: code and extra plots", "Appendix A (code map), Appendix B; notebook; line-by-line document"),
    ("Preprocessed CSV yourname_preprocessed_NCF_data.csv", "data/processed/Ndumiso_Mthethwa_preprocessed_NCF_data.csv"),
    ("Harvard references", "Reference list (UGRansome and PM dataset papers included)"),
    ("Cover page: name, student number, course, instructor", "Cover – fill in student number, course and date"),
    ("Length ≤ 25 pages including cover, contents, lists and references", "Report PDF (check after updating fields in Word)"),
], font=8.5)

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print("wrote", OUT)
