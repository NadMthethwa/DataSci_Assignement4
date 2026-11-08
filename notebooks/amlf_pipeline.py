# %% [markdown]
# # Ransomware Detection Using LLM and XAI Techniques
# **Advanced Machine Learning Framework (AMLF) – Assignment 4**
#
# Pipeline: audit → leakage-aware cleaning → stratified split → EDA → skewness correction and Min-Max scaling →
# feature relevance → numerical-to-text tokenisation → classical / RNN / AutoEncoder baselines →
# dual-source fine-tuning of BERT, RoBERTa and DeBERTa → loss, ROC, attention and embedding analysis →
# SHAP and LIME explanations with explanation-quality metrics → final comparison.
#
# **How to run (Google Colab, GPU runtime):** clone the repository (or upload `data/raw/UGRansome.csv` and
# `data/raw/PM.csv` into the same folder layout), `%cd` into the repository root and run all cells.
# Every figure is written to `outputs/figures`, every table to `outputs/tables` and the final dataset to `data/processed`.

# %%
# Install the two libraries that Google Colab does not ship with by default.
import importlib.util, subprocess, sys
for package in ["lime", "shap", "sentencepiece"]:
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

# %% [markdown]
# ## 1. Imports, configuration and reproducibility

# %%
import os, time, math, json, random, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, OneHotEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, silhouette_score)
import torch
import torch.nn as nn
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"
for folder in [PROC_DIR, FIG_DIR, TAB_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
FAST_DEV_RUN = os.environ.get("AMLF_FAST_DEV_RUN", "0") == "1"
FINAL_CSV = "Ndumiso_Mthethwa_preprocessed_NCF_data.csv"
CACHE_DIR = ROOT / "outputs" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAX_NEW_UNITS = int(os.environ.get("AMLF_MAX_NEW_UNITS", "0"))
NEW_UNITS = 0
LABELS = {0: "Benign", 1: "Ransomware"}
CLASS_PALETTE = {"Benign": "#2a9d8f", "Ransomware": "#e76f51"}
sns.set_theme(style="whitegrid", context="notebook")
print("Project root:", ROOT, "| device:", DEVICE, "| fast dev run:", FAST_DEV_RUN)


def finished_unit(label):
    """Count one newly computed expensive step; optionally stop so a long run can be resumed from the cache."""
    global NEW_UNITS
    NEW_UNITS += 1
    print(f"Cached: {label}")
    if MAX_NEW_UNITS and NEW_UNITS >= MAX_NEW_UNITS:
        raise SystemExit(f"Stopped after {NEW_UNITS} new unit(s); run again to resume from {CACHE_DIR}.")


def save_fig(name):
    """Tidy the current figure, save it as a PNG for the report and display it."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close("all")

# %% [markdown]
# ## 2. Data loading and audit
# Both datasets are loaded exactly as supplied. The audit reports data types, missing values, cardinality and
# duplicates, which drive the cleaning decisions in Section 3.

# %%
ugr_raw = pd.read_csv(RAW_DIR / "UGRansome.csv")
pm_raw = pd.read_csv(RAW_DIR / "PM.csv")


def audit(df, name):
    """Return one row per column with its type, missing values, number of unique values and an example."""
    print(f"{name}: {df.shape[0]} rows x {df.shape[1]} columns | exact duplicate rows: {df.duplicated().sum()}")
    return pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                         "unique": df.nunique(), "example": df.iloc[0].astype(str)})


ugr_audit = audit(ugr_raw, "UGRansome")
pm_audit = audit(pm_raw, "Process Memory")
pd.concat({"UGRansome": ugr_audit, "PM": pm_audit}).to_csv(TAB_DIR / "01_raw_audit.csv")
print(ugr_audit, "\n\n", pm_audit)

# %% [markdown]
# ## 3. Leakage check and data cleaning
# A column that reveals the label on its own (purity of 1.0) is *target leakage*: a model would learn the
# label definition instead of ransomware behaviour. `threats` in UGRansome and `category` / `family` in PM
# are therefore removed. Exact duplicates are dropped (they would otherwise appear in both the training and
# test sets) and feature vectors that occur with *both* labels are removed as contradictory.

# %%
def label_purity(df, column, target):
    """Average share of the majority label inside each value of `column` (1.0 = column fully reveals the label)."""
    return pd.crosstab(df[column], df[target], normalize="index").max(axis=1).mean()


leak_check = pd.DataFrame([
    ("UGRansome", "threats", label_purity(ugr_raw, "threats", "prediction")),
    ("UGRansome", "family", label_purity(ugr_raw, "family", "prediction")),
    ("UGRansome", "flag", label_purity(ugr_raw, "flag", "prediction")),
    ("PM", "category", label_purity(pm_raw, "category", "label")),
    ("PM", "family", label_purity(pm_raw.fillna({"family": "missing"}), "family", "label")),
], columns=["dataset", "column", "mean_label_purity"])
leak_check.to_csv(TAB_DIR / "02_leakage_check.csv", index=False)
print(leak_check)

UGR_CAT = ["protocol", "flag", "family", "address", "seed_address", "ip_address", "clusters", "port"]
UGR_NUM = ["usd", "btc", "netflow_bytes", "time"]
PM_NUM = ["r", "rw", "rx", "rwc", "rwx", "rwxc"]


def clean(df, features, target, positive, name):
    """Keep the chosen features, encode the label as 1 = Ransomware, drop duplicates and contradictory rows."""
    out = df[features + [target]].copy()
    for col in features:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype(str).str.strip()
    out["label"] = (out.pop(target) == positive).astype(int)
    n_start = len(out)
    out = out.drop_duplicates()
    n_dedup = len(out)
    contradictory = out.duplicated(subset=features, keep=False)
    out = out[~contradictory].reset_index(drop=True)
    print(f"{name}: {n_start} rows -> {n_dedup} after removing duplicates -> {len(out)} after removing "
          f"{contradictory.sum()} contradictory rows | ransomware share {out['label'].mean():.3f}")
    return out


ugr = clean(ugr_raw, UGR_CAT + UGR_NUM, "prediction", "Ransomware", "UGRansome")
pm = clean(pm_raw, PM_NUM, "label", "Ransomware", "Process Memory")

feature_table = pd.DataFrame(
    [("UGRansome", c, "Categorical (nominal)", "kept") for c in UGR_CAT[:6]]
    + [("UGRansome", c, "Categorical (numeric code)", "kept") for c in ["clusters", "port"]]
    + [("UGRansome", c, "Numerical (continuous)", "kept") for c in UGR_NUM]
    + [("UGRansome", "threats", "Categorical", "dropped: target leakage"),
       ("UGRansome", "prediction", "Target", "label (1 = Ransomware)")]
    + [("PM", c, "Numerical (count)", "kept") for c in PM_NUM]
    + [("PM", "category", "Categorical", "dropped: target leakage"),
       ("PM", "family", "Categorical", "dropped: target leakage, 1364 missing"),
       ("PM", "label", "Target", "label (1 = Ransomware)")],
    columns=["dataset", "feature", "type", "decision"])
feature_table.to_csv(TAB_DIR / "03_feature_categorisation.csv", index=False)
print(feature_table)

# %% [markdown]
# ## 4. Stratified train / validation / test split (70 / 15 / 15)
# Every transformation below is *fitted on the training split only* and then applied to validation and test,
# so no information from the test data leaks into preprocessing.

# %%
def split(df):
    """Split a dataset into stratified train (70%), validation (15%) and test (15%) parts."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


ugr_splits = split(ugr)
pm_splits = split(pm)
split_table = pd.DataFrame([(name, s, len(d), int(d["label"].sum()), int((1 - d["label"]).sum()))
                            for name, splits in [("UGRansome", ugr_splits), ("PM", pm_splits)]
                            for s, d in splits.items()],
                           columns=["dataset", "split", "rows", "ransomware", "benign"])
split_table.to_csv(TAB_DIR / "04_split_sizes.csv", index=False)
print(split_table)

# %% [markdown]
# ## 5. Exploratory data analysis
# **Figure 1** compares class counts before and after cleaning. **Figure 2** shows the leakage columns.
# **Figure 3** is the triangular (lower-triangle) correlation matrix. **Figure 4** shows the ransomware rate per
# network family and TCP flag, and **Figure 5** compares memory-privilege counts of benign and ransomware processes.

# %%
fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
for ax_bar, ax_pie, raw, target, cleaned, title in [(axes[0], axes[1], ugr_raw, "prediction", ugr, "UGRansome"),
                                                     (axes[2], axes[3], pm_raw, "label", pm, "Process Memory")]:
    counts = pd.DataFrame({"raw": raw[target].value_counts(), "cleaned": cleaned["label"].map(LABELS).value_counts()})
    counts.plot.bar(ax=ax_bar, rot=0, color=["#9aa5b1", "#2a6f97"])
    ax_bar.set_title(f"{title}: class counts before/after cleaning")
    ax_bar.set_ylabel("Rows")
    ax_bar.legend(loc="lower right")
    ax_pie.pie(counts["cleaned"], labels=counts.index, autopct="%1.1f%%", startangle=90,
               colors=[CLASS_PALETTE[c] for c in counts.index])
    ax_pie.set_title(f"{title}: cleaned class share")
save_fig("01_class_balance")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
pd.crosstab(ugr_raw["threats"], ugr_raw["prediction"]).plot.barh(stacked=True, ax=axes[0], color=CLASS_PALETTE)
axes[0].set_title("UGRansome: every 'threats' value maps to one class (leakage)")
axes[0].set_xlabel("Rows")
pd.crosstab(pm_raw["category"], pm_raw["label"]).plot.barh(stacked=True, ax=axes[1], color=CLASS_PALETTE, logx=True)
axes[1].set_title("PM: 'category' maps to one class (leakage, log scale)")
axes[1].set_xlabel("Rows (log scale)")
save_fig("02_leakage_columns")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, df, cols, title in [(axes[0], ugr, UGR_NUM + ["clusters", "port", "label"], "UGRansome"),
                            (axes[1], pm, PM_NUM + ["label"], "Process Memory")]:
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"{title}: Spearman correlation (triangular view)")
save_fig("03_triangular_correlation")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, col in zip(axes, ["family", "flag"]):
    rate = ugr.groupby(col)["label"].mean().sort_values()
    ax.barh(rate.index.astype(str), rate.values, color=sns.color_palette("rocket_r", len(rate)))
    ax.axvline(ugr["label"].mean(), ls="--", c="k", label="overall ransomware rate")
    ax.set_xlabel("Share of ransomware flows")
    ax.set_title(f"UGRansome: ransomware rate by {col}")
    ax.legend(loc="lower right")
save_fig("04_ugr_rate_by_category")

pm_long = pm.melt(id_vars="label", value_vars=PM_NUM, var_name="privilege", value_name="pages")
pm_long["class"] = pm_long["label"].map(LABELS)
plt.figure(figsize=(12, 4.5))
sns.boxplot(data=pm_long, x="privilege", y="pages", hue="class", palette=CLASS_PALETTE)
plt.yscale("symlog")
plt.title("Process Memory: page counts per privilege type by class (symlog scale)")
save_fig("05_pm_boxplots_by_class")

# %% [markdown]
# ## 6. Skewness analysis, normalisation and Min-Max scaling
# For every numerical feature the training-set skewness is measured. Features with |skew| > 0.5 are transformed
# with whichever of log1p, square root or Yeo-Johnson brings skewness closest to zero (Box-Cox is not used
# because several features contain zeros; Yeo-Johnson is its zero-safe generalisation). All features are then
# Min-Max scaled to [0, 1]. **Figures 6–7** show distributions before/after and **Figure 8** shows all scaled
# variables of both datasets in one graph.

# %%
def choose_transform(train_col):
    """Measure skewness under each candidate transform and pick the one closest to zero."""
    candidates = {"none": train_col.values, "log1p": np.log1p(train_col.values), "sqrt": np.sqrt(train_col.values)}
    power = PowerTransformer(method="yeo-johnson", standardize=False).fit(train_col.to_frame())
    candidates["yeo-johnson"] = power.transform(train_col.to_frame()).ravel()
    skews = {k: float(skew(v)) for k, v in candidates.items()}
    best = "none" if abs(skews["none"]) <= 0.5 else min(skews, key=lambda k: abs(skews[k]))
    return best, skews, power


def apply_transform(col, method, power):
    """Apply the transform chosen on the training data to any split."""
    if method == "log1p":
        return np.log1p(col.values)
    if method == "sqrt":
        return np.sqrt(col.values)
    if method == "yeo-johnson":
        return power.transform(col.to_frame()).ravel()
    return col.values


def normalise(splits, num_cols, name):
    """Choose and apply a skewness transform per feature, then Min-Max scale using training statistics."""
    rows, transforms = [], {}
    for col in num_cols:
        method, skews, power = choose_transform(splits["train"][col].astype(float))
        transforms[col] = (method, power)
        rows.append({"dataset": name, "feature": col, "chosen": method, **{f"skew_{k}": round(v, 3) for k, v in skews.items()}})
    transformed = {s: pd.DataFrame({c: apply_transform(df[c].astype(float), *transforms[c]) for c in num_cols})
                   for s, df in splits.items()}
    scaler = MinMaxScaler().fit(transformed["train"])
    scaled = {s: pd.DataFrame(scaler.transform(t), columns=num_cols) for s, t in transformed.items()}
    return pd.DataFrame(rows), transformed, scaled


ugr_skew, ugr_transformed, ugr_scaled = normalise(ugr_splits, UGR_NUM, "UGRansome")
pm_skew, pm_transformed, pm_scaled = normalise(pm_splits, PM_NUM, "PM")
skew_table = pd.concat([ugr_skew, pm_skew], ignore_index=True)
skew_table.to_csv(TAB_DIR / "05_skewness_transforms.csv", index=False)
print(skew_table)


def plot_transforms(splits, transformed, num_cols, table, title, name):
    """Histogram of every feature before (top row) and after (bottom row) its skewness transform."""
    fig, axes = plt.subplots(2, len(num_cols), figsize=(3.3 * len(num_cols), 6.2))
    info = table.set_index("feature")
    for j, col in enumerate(num_cols):
        sns.histplot(splits["train"][col], bins=40, ax=axes[0, j], color="#9aa5b1")
        axes[0, j].set_title(f"{col}: raw (skew {info.loc[col, 'skew_none']:.2f})", fontsize=9)
        chosen = info.loc[col, "chosen"]
        sns.histplot(transformed["train"][col], bins=40, ax=axes[1, j], color="#2a6f97")
        axes[1, j].set_title(f"{col}: {chosen} (skew {info.loc[col, 'skew_' + chosen]:.2f})", fontsize=9)
    fig.suptitle(title, fontsize=12)
    save_fig(name)


plot_transforms(ugr_splits, ugr_transformed, UGR_NUM, ugr_skew, "UGRansome: distributions before and after skewness correction", "06_ugr_skewness")
plot_transforms(pm_splits, pm_transformed, PM_NUM, pm_skew, "Process Memory: distributions before and after skewness correction", "07_pm_skewness")

scaled_long = pd.concat([
    ugr_scaled["train"].add_prefix("UGR: ").assign(label=ugr_splits["train"]["label"].values),
    pm_scaled["train"].add_prefix("PM: ").assign(label=pm_splits["train"]["label"].values),
]).melt(id_vars="label", var_name="feature", value_name="scaled value").dropna()
scaled_long["class"] = scaled_long["label"].map(LABELS)
plt.figure(figsize=(15, 4.8))
sns.boxplot(data=scaled_long, x="feature", y="scaled value", hue="class", palette=CLASS_PALETTE, fliersize=1.5)
plt.axvline(len(UGR_NUM) - 0.5, color="k", ls=":")
plt.xticks(rotation=30, ha="right")
plt.title("All numerical features after skewness correction and Min-Max scaling (training split, both datasets)")
save_fig("08_all_scaled_features")

# %% [markdown]
# ## 7. Feature relevance (feature selection)
# Two complementary criteria rank the original features on the training split: mutual information (a
# model-free dependence measure) and Random Forest impurity importance (summed over one-hot columns).

# %%
def tabular_matrix(splits, scaled, cat_cols):
    """Build the numeric matrix used by classical models: scaled numerics plus one-hot categoricals."""
    groups = list(scaled["train"].columns)
    names = list(groups)
    encoder = None
    if cat_cols:
        encoder = OneHotEncoder(handle_unknown="ignore").fit(splits["train"][cat_cols].astype(str))
        groups += [c for c, cats in zip(cat_cols, encoder.categories_) for _ in cats]
        names += [f"{c}={v}" for c, cats in zip(cat_cols, encoder.categories_) for v in cats]
    mats = {}
    for s in splits:
        parts = [scaled[s].values]
        if cat_cols:
            parts.append(encoder.transform(splits[s][cat_cols].astype(str)).toarray())
        mats[s] = np.hstack(parts)
    return mats, groups, names


ugr_X, ugr_groups, ugr_names = tabular_matrix(ugr_splits, ugr_scaled, UGR_CAT)
pm_X, pm_groups, pm_names = tabular_matrix(pm_splits, pm_scaled, [])
ugr_y = {s: d["label"].values for s, d in ugr_splits.items()}
pm_y = {s: d["label"].values for s, d in pm_splits.items()}


def feature_relevance(splits, scaled, X, groups, y, num_cols, cat_cols, name):
    """Mutual information and Random Forest importance for each original feature."""
    codes = splits["train"][cat_cols].astype(str).apply(lambda c: c.astype("category").cat.codes)
    mi_input = pd.concat([scaled["train"], codes], axis=1)
    mi = mutual_info_classif(mi_input, y["train"], discrete_features=[False] * len(num_cols) + [True] * len(cat_cols),
                             random_state=SEED)
    forest = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    forest.fit(X["train"], y["train"])
    importance = pd.Series(forest.feature_importances_, index=groups).groupby(level=0).sum()
    return pd.DataFrame({"dataset": name, "feature": num_cols + cat_cols, "mutual_information": mi,
                         "rf_importance": importance.reindex(num_cols + cat_cols).values})


relevance = pd.concat([feature_relevance(ugr_splits, ugr_scaled, ugr_X, ugr_groups, ugr_y, UGR_NUM, UGR_CAT, "UGRansome"),
                       feature_relevance(pm_splits, pm_scaled, pm_X, pm_groups, pm_y, PM_NUM, [], "PM")], ignore_index=True)
relevance.to_csv(TAB_DIR / "06_feature_relevance.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for row, name in enumerate(["UGRansome", "PM"]):
    part = relevance[relevance["dataset"] == name]
    for col, metric in enumerate(["mutual_information", "rf_importance"]):
        ordered = part.sort_values(metric)
        axes[row, col].barh(ordered["feature"], ordered[metric], color="#2a6f97" if col == 0 else "#e76f51")
        axes[row, col].set_title(f"{name}: {metric.replace('_', ' ')}")
save_fig("09_feature_relevance")
print(relevance.sort_values(["dataset", "rf_importance"], ascending=[True, False]))

# %% [markdown]
# ## 8. Numerical-to-text transformation (discretisation, binning and tokenisation)
# Each numerical value is mapped to an ordinal word level using **zero-aware quantile binning** fitted on the
# training split: zero gets its own level (`zero`), positive values are split into up to five quantile bins
# (`very low` … `very high`). Every feature becomes a short phrase such as `read write execute pages high`, and
# the phrases of one record are joined with ` | `. Natural-language words are used deliberately so that the
# pre-trained vocabularies of BERT, RoBERTa and DeBERTa already contain the tokens. **Figure 10** shows the
# ransomware rate behind every level token. At the end of this section the preprocessed dataset is exported to
# `data/processed` (it is rebuilt with LLM embedding components in Section 10.4).

# %%
LEVEL_NAMES = {1: ["present"], 2: ["low", "high"], 3: ["low", "medium", "high"],
               4: ["very low", "low", "high", "very high"], 5: ["very low", "low", "medium", "high", "very high"]}
LEVEL_ORDER = ["zero", "present", "very low", "low", "medium", "high", "very high"]
DISPLAY = {"protocol": "protocol", "flag": "flag", "family": "family", "address": "address",
           "seed_address": "seed address", "ip_address": "ip class", "clusters": "cluster", "port": "port",
           "usd": "usd amount", "btc": "btc amount", "netflow_bytes": "netflow bytes", "time": "time",
           "r": "read pages", "rw": "read write pages", "rx": "read execute pages", "rwc": "read write copy pages",
           "rwx": "read write execute pages", "rwxc": "read write execute copy pages"}
UGR_TEXT_FEATURES = UGR_CAT + UGR_NUM


def fit_bins(train_col, n_bins=5):
    """Quantile edges of the strictly positive training values (duplicate edges are merged)."""
    positive = train_col[train_col > 0]
    return np.unique(np.quantile(positive, np.linspace(0, 1, n_bins + 1))) if len(positive) else np.array([0.0])


def to_levels(col, edges):
    """Map numbers to ordinal words; zero (or below) always becomes the word 'zero'."""
    names = LEVEL_NAMES[max(len(edges) - 1, 1)]
    idx = np.clip(np.searchsorted(edges, col.values, side="right") - 1, 0, len(names) - 1)
    levels = np.array(names, dtype=object)[idx]
    levels[col.values <= 0] = "zero"
    return levels


def tokenise(splits, num_cols, feature_order):
    """Turn every record into one phrase per feature; returns phrase tables and the bin edges."""
    edges = {c: fit_bins(splits["train"][c]) for c in num_cols}
    phrases = {}
    for s, df in splits.items():
        table = pd.DataFrame(index=df.index)
        for col in feature_order:
            values = to_levels(df[col], edges[col]) if col in num_cols else df[col].astype(str).str.lower().values
            table[col] = [f"{DISPLAY[col]} {v}" for v in values]
        phrases[s] = table
    return phrases, edges


def phrases_to_text(table):
    """Join the phrases of each record into one sentence separated by ' | '."""
    return table.apply(lambda row: " | ".join(row), axis=1)


ugr_phrases, ugr_edges = tokenise(ugr_splits, UGR_NUM, UGR_TEXT_FEATURES)
pm_phrases, pm_edges = tokenise(pm_splits, PM_NUM, PM_NUM)
ugr_text = {s: phrases_to_text(t) for s, t in ugr_phrases.items()}
pm_text = {s: phrases_to_text(t) for s, t in pm_phrases.items()}

edge_table = pd.DataFrame([(name, c, len(e) - 1, np.round(e, 2).tolist())
                           for name, edges in [("UGRansome", ugr_edges), ("PM", pm_edges)] for c, e in edges.items()],
                          columns=["dataset", "feature", "positive_bins", "edges"])
edge_table.to_csv(TAB_DIR / "07_bin_edges.csv", index=False)
print(edge_table)

before_after = pd.DataFrame({
    "dataset": ["UGRansome", "PM"],
    "raw record": [ugr_splits["train"].iloc[0].drop("label").to_dict(), pm_splits["train"].iloc[0].drop("label").to_dict()],
    "text sequence": [ugr_text["train"].iloc[0], pm_text["train"].iloc[0]]})
before_after.to_csv(TAB_DIR / "08_numeric_to_text_examples.csv", index=False)
for _, r in before_after.iterrows():
    print(f"\n{r['dataset']}\n  raw : {r['raw record']}\n  text: {r['text sequence']}")

level_rates = []
for name, splits, phrases, cols in [("UGR", ugr_splits, ugr_phrases, UGR_NUM), ("PM", pm_splits, pm_phrases, PM_NUM)]:
    for col in cols:
        levels = phrases["train"][col].str.replace(DISPLAY[col] + " ", "", regex=False)
        for level, rate in splits["train"]["label"].groupby(levels.values).mean().items():
            level_rates.append((f"{name}: {col}", level, rate))
level_rates = pd.DataFrame(level_rates, columns=["feature", "level", "ransomware_rate"])
heat = level_rates.pivot(index="feature", columns="level", values="ransomware_rate")
heat = heat[[lvl for lvl in LEVEL_ORDER if lvl in heat.columns]]
plt.figure(figsize=(10, 5.5))
sns.heatmap(heat, annot=True, fmt=".2f", cmap="rocket_r", cbar_kws={"label": "ransomware rate"})
plt.title("Ransomware rate per discretised level (training split) – what each text token signals")
save_fig("10_level_ransomware_rate")


def build_final_dataset(embedder=None):
    """Assemble and save the final preprocessed dataset (optionally with LLM embedding components)."""
    frames, pca = [], None
    if embedder is not None:
        pca = PCA(n_components=16, random_state=SEED).fit(embedder(llm_frame("train")))
    for source, splits, scaled, text in [("UGRansome", ugr_splits, ugr_scaled, ugr_text), ("PM", pm_splits, pm_scaled, pm_text)]:
        for s in ["train", "val", "test"]:
            df = pd.concat([splits[s].reset_index(drop=True), scaled[s].add_prefix("scaled_")], axis=1)
            df.insert(0, "split", s)
            df.insert(0, "source", source)
            df["label_name"] = df["label"].map(LABELS)
            df["llm_text"] = text[s].values
            if pca is not None:
                pair = pd.DataFrame({"text_a": text[s].values if source == "PM" else "none",
                                     "text_b": "none" if source == "PM" else text[s].values, "label": df["label"]})
                emb = pd.DataFrame(pca.transform(embedder(pair)), columns=[f"emb_pc{k + 1}" for k in range(16)])
                df = pd.concat([df, emb], axis=1)
            frames.append(df)
    final = pd.concat(frames, ignore_index=True)
    final.to_csv(PROC_DIR / FINAL_CSV, index=False)
    print(f"Saved {PROC_DIR / FINAL_CSV}: {final.shape[0]} rows x {final.shape[1]} columns")
    return final


final_dataset = build_final_dataset()

# %% [markdown]
# ## 9. Baselines: classical ML, RNN and AutoEncoder feature extraction
# All baselines use the same splits. Classical models use the scaled + one-hot matrix; a TF-IDF model and a
# bidirectional GRU (RNN) use the same token sequences that the LLMs receive. An AutoEncoder compresses the
# features into a 4-dimensional code to test research question 5. Class imbalance is handled with balanced
# class weights.

# %%
RESULTS, ROC_STORE = [], {}


def record(model, dataset, y_true, prob, train_time, infer_time, family):
    """Compute all evaluation metrics for one model on one dataset and store them."""
    pred = (prob >= 0.5).astype(int)
    row = {"model": model, "family": family, "dataset": dataset,
           "accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
           "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
           "f1_macro": f1_score(y_true, pred, average="macro"), "roc_auc": roc_auc_score(y_true, prob),
           "train_time_s": train_time, "infer_time_s": infer_time}
    RESULTS.append(row)
    ROC_STORE[(model, dataset)] = (np.asarray(y_true), np.asarray(prob))
    return row


def fit_and_record(name, model, X, y, dataset, family):
    """Train a scikit-learn model, time it and record its test metrics."""
    start = time.time()
    model.fit(X["train"], y["train"])
    train_time = time.time() - start
    start = time.time()
    prob = model.predict_proba(X["test"])[:, 1]
    return record(name, dataset, y["test"], prob, train_time, time.time() - start, family)


SKLEARN_MODELS = {
    "Logistic Regression": lambda: LogisticRegression(class_weight="balanced", max_iter=3000),
    "K-Nearest Neighbours": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1),
}
for dataset, X, y, texts in [("UGRansome", ugr_X, ugr_y, ugr_text), ("PM", pm_X, pm_y, pm_text)]:
    for name, make in SKLEARN_MODELS.items():
        fit_and_record(name, make(), X, y, dataset, "Classical ML")
    vectoriser = TfidfVectorizer(ngram_range=(1, 2)).fit(texts["train"])
    X_tfidf = {s: vectoriser.transform(t) for s, t in texts.items()}
    fit_and_record("TF-IDF + Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=3000), X_tfidf, y, dataset, "Classical ML")


def words(text):
    """Split a token sequence into individual words (the ' | ' separators are dropped)."""
    return text.replace("|", " ").split()


def build_vocab(texts):
    """Assign an integer id to every word seen in the training texts (0 = padding, 1 = unknown)."""
    vocab = {"<pad>": 0, "<unk>": 1}
    for text in texts:
        for w in words(text):
            vocab.setdefault(w, len(vocab))
    return vocab


def encode_words(texts, vocab):
    """Convert texts to a zero-padded id matrix plus the true length of each sequence."""
    seqs = [[vocab.get(w, 1) for w in words(t)] for t in texts]
    lengths = torch.tensor([len(s) for s in seqs])
    padded = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = torch.tensor(s)
    return padded, lengths


def class_weights(y):
    """Balanced class weights: n_samples / (2 * n_samples_in_class)."""
    return torch.tensor(len(y) / (2 * np.bincount(y, minlength=2)), dtype=torch.float32)


class GRUClassifier(nn.Module):
    """Word embedding -> bidirectional GRU -> linear layer over the final hidden states."""
    def __init__(self, vocab_size, dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.gru = nn.GRU(dim, dim, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * dim, 2)

    def forward(self, ids, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(ids), lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.out(torch.cat([hidden[0], hidden[1]], dim=1))


def run_gru(texts, y, dataset, epochs=12):
    """Train the GRU on the token sequences and record its test metrics."""
    torch.manual_seed(SEED)
    vocab = build_vocab(texts["train"])
    data = {s: encode_words(list(t), vocab) for s, t in texts.items()}
    model = GRUClassifier(len(vocab)).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y["train"]).to(DEVICE))
    start = time.time()
    for _ in range(epochs):
        model.train()
        order = np.random.permutation(len(y["train"]))
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            logits = model(data["train"][0][idx].to(DEVICE), data["train"][1][idx])
            loss = loss_fn(logits, torch.tensor(y["train"][idx], device=DEVICE))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    train_time = time.time() - start
    model.eval()
    start = time.time()
    with torch.no_grad():
        prob = torch.softmax(model(data["test"][0].to(DEVICE), data["test"][1]), dim=1)[:, 1].cpu().numpy()
    record("GRU (RNN)", dataset, y["test"], prob, train_time, time.time() - start, "Deep learning baseline")


class AutoEncoder(nn.Module):
    """Dense AutoEncoder: input -> 32 -> code -> 32 -> input."""
    def __init__(self, n_inputs, code_size=4):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_inputs, 32), nn.ReLU(), nn.Linear(32, code_size))
        self.decoder = nn.Sequential(nn.Linear(code_size, 32), nn.ReLU(), nn.Linear(32, n_inputs))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def run_autoencoder(X, y, dataset, epochs=400):
    """Train the AutoEncoder on training features, then classify using only the 4-d codes."""
    torch.manual_seed(SEED)
    model = AutoEncoder(X["train"].shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    x_train = torch.tensor(X["train"], dtype=torch.float32)
    start = time.time()
    for _ in range(epochs):
        loss = ((model(x_train) - x_train) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    ae_time = time.time() - start
    with torch.no_grad():
        codes = {s: model.encoder(torch.tensor(m, dtype=torch.float32)).numpy() for s, m in X.items()}
    for name, clf in [("AutoEncoder + Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=3000)),
                      ("AutoEncoder + Random Forest", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1))]:
        row = fit_and_record(name, clf, codes, y, dataset, "Feature extraction")
        row["train_time_s"] += ae_time
    print(f"{dataset}: AutoEncoder reconstruction MSE = {loss.item():.4f}")
    return codes


for dataset, X, y, texts in [("UGRansome", ugr_X, ugr_y, ugr_text), ("PM", pm_X, pm_y, pm_text)]:
    run_gru(texts, y, dataset)
ugr_codes = run_autoencoder(ugr_X, ugr_y, "UGRansome")
pm_codes = run_autoencoder(pm_X, pm_y, "PM")

baseline_results = pd.DataFrame(RESULTS)
baseline_results.to_csv(TAB_DIR / "09_baseline_results.csv", index=False)
print(baseline_results.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
for ax, codes, X, names, name in [(axes[0], ugr_codes, ugr_X, ugr_names, "UGRansome"), (axes[1], pm_codes, pm_X, pm_names, "PM")]:
    corr = pd.DataFrame(np.corrcoef(np.hstack([codes["train"], X["train"]]).T)[:4, 4:],
                        index=[f"code {i + 1}" for i in range(4)], columns=names).fillna(0)
    corr = corr[corr.abs().max().sort_values(ascending=False).index[:12]]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, annot_kws={"size": 7})
    ax.set_title(f"{name}: AutoEncoder codes vs the 12 most correlated inputs")
    ax.tick_params(axis="y", rotation=0)
save_fig("11_autoencoder_code_correlation")

# %% [markdown]
# ### 9.1 Reinforcement-learning baseline (Deep Q-Network classifier)
# Research question 3 also names reinforcement learning (RL). Classification is framed as a sequential decision
# game (Lin, Chen and Qi, 2020): at every step the agent sees one training record (the state), chooses a class
# (the action) and receives a reward of +1 / -1 for a correct / wrong minority-class decision and +r / -r for the
# majority class, with r = minority count / majority count, so class imbalance is handled through the reward.
# Misclassifying a minority record ends the episode. A Q-network learns the expected reward of each action,
# using experience replay and a target network (Mnih et al., 2015). It uses the same scaled + one-hot features
# as the classical models.

# %%
class QNetwork(nn.Module):
    """Q-network: record features -> 64 -> 64 -> one Q-value per action (Benign, Ransomware)."""
    def __init__(self, n_inputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


def run_dqn(X, y, dataset, steps=20000, gamma=0.1, batch=64):
    """Train a Deep Q-Network classifier with class-dependent rewards and record its test metrics."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    states = torch.tensor(np.asarray(X["train"]), dtype=torch.float32)
    labels = np.asarray(y["train"])
    counts = np.bincount(labels, minlength=2)
    minority = int(counts.argmin())
    reward_size = np.where(np.arange(2) == minority, 1.0, counts.min() / counts.max())
    q_net, target_net = QNetwork(states.shape[1]), QNetwork(states.shape[1])
    target_net.load_state_dict(q_net.state_dict())
    optimiser = torch.optim.Adam(q_net.parameters(), lr=1e-3)
    order = np.concatenate([rng.permutation(len(labels)) for _ in range(steps // len(labels) + 2)])
    memory = {"s": np.zeros(steps, dtype=int), "a": np.zeros(steps, dtype=int), "r": np.zeros(steps, dtype=np.float32),
              "s2": np.zeros(steps, dtype=int), "done": np.zeros(steps, dtype=np.float32)}
    start = time.time()
    for step in range(steps):
        i, j = order[step], order[step + 1]
        epsilon = max(0.05, 1.0 - step / (0.5 * steps))
        if rng.random() < epsilon:
            action = int(rng.integers(2))
        else:
            with torch.no_grad():
                action = int(q_net(states[i]).argmax())
        correct = action == labels[i]
        memory["s"][step], memory["a"][step], memory["s2"][step] = i, action, j
        memory["r"][step] = reward_size[labels[i]] * (1 if correct else -1)
        memory["done"][step] = float(not correct and labels[i] == minority)
        if step >= batch:
            idx = rng.integers(0, step + 1, batch)
            with torch.no_grad():
                next_value = target_net(states[memory["s2"][idx]]).max(dim=1).values
                target = torch.tensor(memory["r"][idx]) + gamma * next_value * (1 - torch.tensor(memory["done"][idx]))
            q = q_net(states[memory["s"][idx]]).gather(1, torch.tensor(memory["a"][idx]).unsqueeze(1)).squeeze(1)
            loss = nn.functional.mse_loss(q, target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if step % 500 == 0:
            target_net.load_state_dict(q_net.state_dict())
    train_time = time.time() - start
    start = time.time()
    with torch.no_grad():
        q_test = q_net(torch.tensor(np.asarray(X["test"]), dtype=torch.float32))
    prob = torch.sigmoid(q_test[:, 1] - q_test[:, 0]).numpy()
    return record("Deep Q-Network (RL)", dataset, y["test"], prob, train_time, time.time() - start, "Reinforcement learning")


for dataset, X, y in [("UGRansome", ugr_X, ugr_y), ("PM", pm_X, pm_y)]:
    row = run_dqn(X, y, dataset)
    print(f"{dataset}: DQN macro-F1 = {row['f1_macro']:.4f}, ROC-AUC = {row['roc_auc']:.4f}")
baseline_results = pd.DataFrame(RESULTS)
baseline_results.to_csv(TAB_DIR / "09_baseline_results.csv", index=False)

# %% [markdown]
# ## 10. Dual-source LLM fine-tuning (BERT, RoBERTa, DeBERTa)
# One model per architecture is trained on **both** datasets at once. Each record is a sentence pair:
# segment A carries process-memory tokens and segment B carries network-traffic tokens (the missing source is
# the word `none`). The tokenizer inserts `[CLS] A [SEP] B [SEP]`; in BERT the segment embeddings EA/EB mark the
# two sources, and positional embeddings keep token order. The `[CLS]` representation feeds a two-class head.
# The loss is weighted so that each (source, class) group contributes equally, which addresses the PM class
# imbalance. The checkpoint with the best validation macro-F1 is kept.

# %%
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

LLM_CHECKPOINTS = {"BERT": "bert-base-uncased", "RoBERTa": "roberta-base", "DeBERTa": "microsoft/deberta-v3-base"}
if os.environ.get("AMLF_CHECKPOINT_DIR"):
    LLM_CHECKPOINTS = {k: str(Path(os.environ["AMLF_CHECKPOINT_DIR"]) / k.lower()) for k in LLM_CHECKPOINTS}
MAX_LEN, EPOCHS, BATCH_SIZE, LR = 128, 3, 32, 2e-5
CPU_PROFILE = DEVICE.type == "cpu" and not FAST_DEV_RUN
if FAST_DEV_RUN:
    EPOCHS = 1
if CPU_PROFILE:
    EPOCHS = 2
print(f"Epochs: {EPOCHS} | CPU profile (reduced settings without a GPU): {CPU_PROFILE}")


def llm_frame(split):
    """Stack PM and UGRansome records of one split as (text_a = memory, text_b = network) pairs."""
    pm_part = pd.DataFrame({"text_a": pm_text[split].values, "text_b": "none",
                            "label": pm_splits[split]["label"].values, "source": "PM", "row": np.arange(len(pm_text[split]))})
    ugr_part = pd.DataFrame({"text_a": "none", "text_b": ugr_text[split].values,
                             "label": ugr_splits[split]["label"].values, "source": "UGRansome", "row": np.arange(len(ugr_text[split]))})
    frame = pd.concat([pm_part, ugr_part], ignore_index=True)
    if FAST_DEV_RUN:
        frame = pd.concat([g.sample(min(len(g), 150), random_state=SEED) for _, g in frame.groupby("source")], ignore_index=True)
    return frame


llm_train, llm_val, llm_test = llm_frame("train"), llm_frame("val"), llm_frame("test")
group_size = llm_train.groupby(["source", "label"])["label"].transform("count")
llm_train["weight"] = len(llm_train) / (4 * group_size)
print(llm_train.groupby(["source", "label"])["weight"].agg(["count", "first"]))


def encode(tokenizer, model, frame, **kwargs):
    """Tokenise sentence pairs; drop segment ids for models without segment embeddings (RoBERTa, DeBERTa-v3)."""
    enc = tokenizer(list(frame["text_a"]), list(frame["text_b"]), padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt", **kwargs)
    if getattr(model.config, "type_vocab_size", 0) < 2:
        enc.pop("token_type_ids", None)
    return enc


@torch.no_grad()
def llm_predict(model, tokenizer, frame, batch=256):
    """Return the ransomware probability for every row and the mean cross-entropy loss."""
    model.eval()
    probs, total_loss = [], 0.0
    for i in range(0, len(frame), batch):
        part = frame.iloc[i:i + batch]
        enc = encode(tokenizer, model, part).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(**enc).logits.float()
        labels = torch.tensor(part["label"].values, device=DEVICE)
        total_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs), total_loss / len(frame)


def predict_texts(model, tokenizer, texts, source):
    """Probability of ransomware for raw token sequences of one source (used by SHAP and LIME)."""
    frame = pd.DataFrame({"text_a": list(texts) if source == "PM" else "none",
                          "text_b": "none" if source == "PM" else list(texts), "label": 0})
    return llm_predict(model, tokenizer, frame)[0]


@torch.no_grad()
def cls_embeddings(model, tokenizer, frame, batch=256):
    """Final-layer [CLS] vector of every row (the representation the classifier head sees)."""
    model.eval()
    out = []
    for i in range(0, len(frame), batch):
        enc = encode(tokenizer, model, frame.iloc[i:i + batch]).to(DEVICE)
        out.append(model(**enc, output_hidden_states=True).hidden_states[-1][:, 0].float().cpu().numpy())
    return np.vstack(out)


def fine_tune(name, checkpoint):
    """Fine-tune one pre-trained transformer with a weighted loss and keep the best validation epoch."""
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2, attn_implementation="eager", dtype=torch.float32).to(DEVICE)
    emb_before = cls_embeddings(model, tokenizer, llm_test)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(llm_train) / BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimiser, int(0.1 * steps_per_epoch * EPOCHS), steps_per_epoch * EPOCHS)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=USE_AMP)
    history = {"step": [], "train_loss": [], "epoch": [], "val_loss": [], "val_f1_macro": []}
    best_f1, best_state, step = -1.0, None, 0
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = np.random.permutation(len(llm_train))
        for i in range(0, len(order), BATCH_SIZE):
            batch = llm_train.iloc[order[i:i + BATCH_SIZE]]
            enc = encode(tokenizer, model, batch).to(DEVICE)
            labels = torch.tensor(batch["label"].values, device=DEVICE)
            weights = torch.tensor(batch["weight"].values, dtype=torch.float32, device=DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(**enc).logits
            loss = (nn.functional.cross_entropy(logits.float(), labels, reduction="none") * weights).sum() / weights.sum()
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            step += 1
            history["step"].append(step)
            history["train_loss"].append(loss.item())
        val_prob, val_loss = llm_predict(model, tokenizer, llm_val)
        val_f1 = f1_score(llm_val["label"], (val_prob >= 0.5).astype(int), average="macro")
        history["epoch"].append(epoch)
        history["val_loss"].append(val_loss)
        history["val_f1_macro"].append(val_f1)
        print(f"{name} | epoch {epoch} | train loss {np.mean(history['train_loss'][-steps_per_epoch:]):.4f} "
              f"| val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - start
    model.load_state_dict(best_state)
    history["steps_per_epoch"] = steps_per_epoch
    history["best_val_f1"] = best_f1
    return model, tokenizer, history, train_time, emb_before


LLMS, HISTORIES, EMB_BEFORE, LLM_INFO = {}, {}, {}, []
for name, checkpoint in LLM_CHECKPOINTS.items():
    model_dir = CACHE_DIR / name.lower()
    if (model_dir / "run.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, attn_implementation="eager", dtype=torch.float32).to(DEVICE)
        saved = json.loads((model_dir / "run.json").read_text())
        history, train_time = saved["history"], saved["train_time"]
        emb_before = np.load(model_dir / "emb_before.npy")
        print(f"{name}: loaded fine-tuned model from {model_dir}")
    else:
        model, tokenizer, history, train_time, emb_before = fine_tune(name, checkpoint)
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        np.save(model_dir / "emb_before.npy", emb_before)
        (model_dir / "run.json").write_text(json.dumps({"history": history, "train_time": train_time}))
        finished_unit(f"{name} fine-tuned")
    start = time.time()
    test_prob, test_loss = llm_predict(model, tokenizer, llm_test)
    infer_time = time.time() - start
    for source in ["UGRansome", "PM"]:
        mask = (llm_test["source"] == source).values
        record(f"{name} (fine-tuned)", source, llm_test["label"].values[mask], test_prob[mask],
               train_time, infer_time * mask.mean(), "LLM")
    LLMS[name], HISTORIES[name], EMB_BEFORE[name] = (model, tokenizer), history, emb_before
    lengths = encode(tokenizer, model, llm_train)["attention_mask"].sum(dim=1)
    LLM_INFO.append({"model": name, "checkpoint": checkpoint, "parameters_millions": sum(p.numel() for p in model.parameters()) / 1e6,
                     "train_time_s": train_time, "test_loss": test_loss, "best_val_f1_macro": history["best_val_f1"],
                     "mean_tokens": float(lengths.float().mean()), "max_tokens": int(lengths.max())})
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

llm_info = pd.DataFrame(LLM_INFO)
llm_info.to_csv(TAB_DIR / "10_llm_training_summary.csv", index=False)
pd.DataFrame([{"model": m, "epoch": e, "val_loss": vl, "val_f1_macro": vf} for m, h in HISTORIES.items()
              for e, vl, vf in zip(h["epoch"], h["val_loss"], h["val_f1_macro"])]).to_csv(TAB_DIR / "11_llm_epoch_history.csv", index=False)
results = pd.DataFrame(RESULTS)
results.to_csv(TAB_DIR / "12_all_results.csv", index=False)
print(llm_info.round(3).to_string())
print(results[results["family"] == "LLM"].round(4).to_string())

# %% [markdown]
# ### 10.1 Loss curves, ROC curves and confusion matrices
# **Figure 12** shows the training loss per optimisation step (raw and smoothed) with the validation loss after
# each epoch. **Figure 13** compares ROC curves of all models. **Figure 14** shows the LLM confusion matrices.

# %%
fig, axes = plt.subplots(1, len(HISTORIES), figsize=(5.5 * len(HISTORIES), 4.2), squeeze=False)
for ax, (name, h) in zip(axes[0], HISTORIES.items()):
    ax.plot(h["step"], h["train_loss"], alpha=0.3, color="#2a6f97", label="train loss (step)")
    ax.plot(h["step"], pd.Series(h["train_loss"]).rolling(25, min_periods=1).mean(), color="#2a6f97", label="train loss (smoothed)")
    ax.plot(np.array(h["epoch"]) * h["steps_per_epoch"], h["val_loss"], "o-", color="#e76f51", label="validation loss (epoch)")
    ax.set_title(f"{name}: loss during fine-tuning")
    ax.set_xlabel("optimisation step")
    ax.set_ylabel("cross-entropy loss")
    ax.legend()
save_fig("12_llm_loss_curves")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, dataset in zip(axes, ["UGRansome", "PM"]):
    for (model_name, ds), (y_true, prob) in ROC_STORE.items():
        if ds != dataset:
            continue
        fpr, tpr, _ = roc_curve(y_true, prob)
        is_llm = "fine-tuned" in model_name
        ax.plot(fpr, tpr, lw=2.2 if is_llm else 1.1, ls="-" if is_llm else "--",
                label=f"{model_name} (AUC {roc_auc_score(y_true, prob):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
    ax.set_title(f"{dataset}: ROC curves on the test split")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=7, loc="lower right")
save_fig("13_roc_curves")

fig, axes = plt.subplots(2, len(LLMS), figsize=(4.5 * len(LLMS), 8), squeeze=False)
for j, name in enumerate(LLMS):
    for i, dataset in enumerate(["UGRansome", "PM"]):
        y_true, prob = ROC_STORE[(f"{name} (fine-tuned)", dataset)]
        cm = confusion_matrix(y_true, (prob >= 0.5).astype(int))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[i, j],
                    xticklabels=list(LABELS.values()), yticklabels=list(LABELS.values()))
        axes[i, j].set_title(f"{name} on {dataset}")
        axes[i, j].set_xlabel("predicted")
        axes[i, j].set_ylabel("actual")
save_fig("14_llm_confusion_matrices")

# %% [markdown]
# ### 10.2 Attention-weight analysis
# The `[CLS]` token's last-layer attention (averaged over heads) is mapped back to the feature phrase each
# sub-word token belongs to, giving a feature-level attention profile (**Figure 15**). **Figure 16** shows a
# full token-by-token attention map for one test record per source.

# %%
def phrase_spans(text):
    """Character start/end of every ' | '-separated phrase in a token sequence."""
    spans, pos = [], 0
    for phrase in text.split(" | "):
        spans.append((pos, pos + len(phrase)))
        pos += len(phrase) + 3
    return spans


@torch.no_grad()
def feature_attention(model, tokenizer, frame, source, features, batch=64):
    """Average last-layer [CLS] attention received by the tokens of each feature, normalised to sum to 1."""
    side = 0 if source == "PM" else 1
    text_col = "text_a" if side == 0 else "text_b"
    per_row = np.zeros((len(frame), len(features)))
    for i in range(0, len(frame), batch):
        part = frame.iloc[i:i + batch]
        enc = encode(tokenizer, model, part, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping").tolist()
        attention = model(**enc.to(DEVICE), output_attentions=True).attentions[-1].mean(dim=1)[:, 0, :].float().cpu().numpy()
        for r in range(len(part)):
            text = part[text_col].iloc[r]
            ends = [e for _, e in phrase_spans(text)]
            seq_ids = enc.sequence_ids(r)
            for t, (s, e) in enumerate(offsets[r]):
                if seq_ids[t] != side or e <= s or text[s:e].strip() in ("", "|"):
                    continue
                j = int(np.searchsorted(ends, (s + e) / 2))
                per_row[i + r, min(j, len(features) - 1)] += attention[r, t]
    per_row = per_row / per_row.sum(axis=1, keepdims=True)
    return per_row


ATTN_ROWS = 50 if FAST_DEV_RUN else 400
attention_tables = []
for source, features in [("UGRansome", UGR_TEXT_FEATURES), ("PM", PM_NUM)]:
    subset = llm_test[llm_test["source"] == source].head(ATTN_ROWS)
    for name, (model, tokenizer) in LLMS.items():
        att = feature_attention(model, tokenizer, subset, source, features).mean(axis=0)
        attention_tables.append(pd.DataFrame({"model": name, "source": source, "feature": features, "attention": att}))
attention_table = pd.concat(attention_tables, ignore_index=True)
attention_table.to_csv(TAB_DIR / "13_feature_attention.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, source in zip(axes, ["UGRansome", "PM"]):
    part = attention_table[attention_table["source"] == source]
    sns.barplot(data=part, y="feature", x="attention", hue="model", ax=ax, palette="viridis")
    ax.set_title(f"{source}: share of [CLS] attention per feature (last layer)")
save_fig("15_feature_attention")

fig, axes = plt.subplots(2, len(LLMS), figsize=(6.5 * len(LLMS), 12), squeeze=False)
for i, source in enumerate(["UGRansome", "PM"]):
    example = llm_test[(llm_test["source"] == source) & (llm_test["label"] == 1)].head(1)
    for j, (name, (model, tokenizer)) in enumerate(LLMS.items()):
        enc = encode(tokenizer, model, example).to(DEVICE)
        with torch.no_grad():
            att = model(**enc, output_attentions=True).attentions[-1].mean(dim=1)[0].float().cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
        sns.heatmap(att, xticklabels=tokens, yticklabels=tokens, cmap="magma", ax=axes[i, j], cbar=False)
        axes[i, j].tick_params(labelsize=5)
        axes[i, j].set_title(f"{name}: last-layer attention, {source} ransomware record", fontsize=10)
save_fig("16_token_attention_maps")

# %% [markdown]
# ### 10.3 Embeddings before and after fine-tuning
# The 768-dimensional `[CLS]` embeddings of the test set are projected to 2-D with PCA before fine-tuning
# (pre-trained weights) and after fine-tuning (**Figure 17**); silhouette scores quantify class separation.
# **Figure 18** correlates the main embedding components with the scaled input features. The best model's
# embeddings (16 PCA components) are appended to the final preprocessed CSV.

# %%
silhouette_rows = []
fig, axes = plt.subplots(2, len(LLMS), figsize=(5.5 * len(LLMS), 9), squeeze=False)
labels_test = llm_test["label"].values
for j, (name, (model, tokenizer)) in enumerate(LLMS.items()):
    emb_after = cls_embeddings(model, tokenizer, llm_test)
    for i, (stage, emb) in enumerate([("before fine-tuning", EMB_BEFORE[name]), ("after fine-tuning", emb_after)]):
        points = PCA(n_components=2, random_state=SEED).fit_transform(emb)
        score = silhouette_score(emb, labels_test, sample_size=min(2000, len(emb)), random_state=SEED)
        silhouette_rows.append({"model": name, "stage": stage, "silhouette_by_label": score})
        for source, marker in [("UGRansome", "o"), ("PM", "^")]:
            for label, colour in [(0, CLASS_PALETTE["Benign"]), (1, CLASS_PALETTE["Ransomware"])]:
                m = (llm_test["source"].values == source) & (labels_test == label)
                axes[i, j].scatter(points[m, 0], points[m, 1], s=6, alpha=0.5, marker=marker, c=colour,
                                   label=f"{source} {LABELS[label]}")
        axes[i, j].set_title(f"{name} {stage} (silhouette {score:.2f})")
axes[0, 0].legend(markerscale=3, fontsize=8)
save_fig("17_embeddings_before_after")
silhouette_table = pd.DataFrame(silhouette_rows)
silhouette_table.to_csv(TAB_DIR / "14_embedding_silhouette.csv", index=False)
print(silhouette_table)

best_name = max(HISTORIES, key=lambda n: HISTORIES[n]["best_val_f1"])
best_model, best_tokenizer = LLMS[best_name]
print("Best model on validation macro-F1:", best_name)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, source, scaled in [(axes[0], "UGRansome", ugr_scaled), (axes[1], "PM", pm_scaled)]:
    part = llm_test[llm_test["source"] == source]
    components = PCA(n_components=5, random_state=SEED).fit_transform(cls_embeddings(best_model, best_tokenizer, part))
    features = scaled["test"].iloc[part["row"].values].reset_index(drop=True)
    corr = pd.concat([pd.DataFrame(components, columns=[f"PC{k + 1}" for k in range(5)]), features], axis=1).corr(method="spearman")
    sns.heatmap(corr.iloc[:5, 5:], annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"{source}: {best_name} embedding components vs scaled features")
save_fig("18_embedding_feature_correlation")

example = llm_test[llm_test["source"] == "PM"].head(1)
enc = encode(best_tokenizer, best_model, example)
embedding_example = pd.DataFrame({
    "stage": ["raw record", "text sequence", "token ids (first 20)", "tokens (first 20)", "[CLS] embedding (first 8 dims)"],
    "value": [str(pm_splits["test"].iloc[int(example["row"].iloc[0])][PM_NUM].to_dict()), example["text_a"].iloc[0],
              str(enc["input_ids"][0][:20].tolist()), str(best_tokenizer.convert_ids_to_tokens(enc["input_ids"][0][:20])),
              str(np.round(cls_embeddings(best_model, best_tokenizer, example)[0][:8], 3).tolist())]})
embedding_example.to_csv(TAB_DIR / "15_embedding_example.csv", index=False)
print(embedding_example.to_string())

# %% [markdown]
# ### 10.4 Final preprocessed dataset export (with embeddings)
# The CSV written in Section 8 is rebuilt; it now also contains 16 PCA components of the best model's `[CLS]` embedding.

# %%
final_dataset = build_final_dataset(lambda frame: cls_embeddings(best_model, best_tokenizer, frame))
print(final_dataset.head())

# %% [markdown]
# ## 11. Explainable AI: SHAP and LIME
# Both explainers work on the same interpretable units: the feature phrases (tokenised inputs). An instance is
# represented as a vector of phrase indices; an "absent" feature is replaced by the value of a training record
# (SHAP background sample / LIME training distribution), so perturbed inputs remain realistic sentences.
#
# Explanation quality is measured with: **fidelity** (drop in the model's confidence when the top-k features
# are replaced, compared with a random ranking: a faithful explanation causes a bigger drop), **stability**
# (rank correlation between two runs with different random seeds), **agreement** (rank correlation between the
# SHAP, LIME and attention rankings) and **runtime per explained instance**.

# %%
import shap
from lime.lime_tabular import LimeTabularExplainer

N_EXPLAIN = 5 if FAST_DEV_RUN else 20 if CPU_PROFILE else 40
N_STABILITY = 3 if FAST_DEV_RUN else 5 if CPU_PROFILE else 10
SHAP_NSAMPLES = 60 if FAST_DEV_RUN else 150 if CPU_PROFILE else 300
LIME_SAMPLES = 200 if FAST_DEV_RUN else 500 if CPU_PROFILE else 1000
N_BACKGROUND = 5 if CPU_PROFILE else 10
pd.DataFrame([{"device": DEVICE.type, "epochs": EPOCHS, "explained_records": N_EXPLAIN, "stability_records": N_STABILITY,
               "shap_nsamples": SHAP_NSAMPLES, "shap_background": N_BACKGROUND, "lime_samples": LIME_SAMPLES}]
             ).to_csv(TAB_DIR / "19_run_settings.csv", index=False)


def codebook_for(phrases, features):
    """All possible phrases of every feature, so each phrase can be represented by an integer index."""
    every = pd.concat(list(phrases.values()))
    return {f: sorted(every[f].unique()) for f in features}


def to_codes(table, codebook):
    """Phrase table -> integer matrix (one column per feature)."""
    return np.column_stack([table[f].map({p: i for i, p in enumerate(codebook[f])}).values for f in codebook])


def to_texts(Z, codebook):
    """Integer matrix -> token sequences understood by the fine-tuned models."""
    feats = list(codebook)
    return [" | ".join(codebook[f][int(round(z))] for f, z in zip(feats, row)) for row in np.asarray(Z)]


def make_predictor(model, tokenizer, codebook, source):
    """Function mapping integer feature matrices to ransomware probabilities."""
    return lambda Z: predict_texts(model, tokenizer, to_texts(Z, codebook), source)


def shap_explain(f, Z, background, seed):
    """Kernel SHAP values (probability scale) for the rows of Z."""
    np.random.seed(seed)
    values = shap.KernelExplainer(f, background).shap_values(Z, nsamples=SHAP_NSAMPLES, silent=True)
    return np.array(values[0] if isinstance(values, list) else values).reshape(len(Z), -1)


def lime_explain(f, Z, Z_train, features, codebook, seed):
    """LIME weights for the ransomware class for the rows of Z."""
    explainer = LimeTabularExplainer(Z_train, feature_names=features, categorical_features=list(range(len(features))),
                                     categorical_names={j: codebook[c] for j, c in enumerate(features)},
                                     class_names=list(LABELS.values()), discretize_continuous=False, random_state=seed)
    weights = np.zeros(Z.shape, dtype=float)
    for k, row in enumerate(Z):
        exp = explainer.explain_instance(row, lambda D: np.column_stack([1 - f(D), f(D)]), labels=(1,),
                                         num_features=len(features), num_samples=LIME_SAMPLES)
        for j, w in exp.as_map()[1]:
            weights[k, j] = w
    return weights


def deletion_drop(f, Z, attributions, Z_train, k, rng, repeats=3):
    """Mean drop in confidence of the predicted class after replacing the top-k ranked features."""
    base = f(Z)
    predicted = base >= 0.5
    base_conf = np.where(predicted, base, 1 - base)
    top = np.argsort(-np.abs(attributions), axis=1)[:, :k]
    rows = np.arange(len(Z))[:, None]
    drops = []
    for _ in range(repeats):
        donors = Z_train[rng.choice(len(Z_train), len(Z))]
        perturbed = Z.copy()
        perturbed[rows, top] = donors[rows, top]
        p = f(perturbed)
        drops.append(np.mean(base_conf - np.where(predicted, p, 1 - p)))
    return float(np.mean(drops))


def mean_rank_corr(a, b):
    """Average Spearman correlation between matching rows of two attribution matrices."""
    values = [spearmanr(np.abs(x), np.abs(y))[0] for x, y in zip(a, b)]
    return float(np.nanmean(values))


XAI_LOCAL, XAI_GLOBAL, XAI_QUALITY = {}, [], []
for source, phrases, features, test_frame in [("UGRansome", ugr_phrases, UGR_TEXT_FEATURES, ugr_text["test"]),
                                              ("PM", pm_phrases, PM_NUM, pm_text["test"])]:
    rng = np.random.RandomState(SEED)
    codebook = codebook_for(phrases, features)
    Z_train, Z_test = to_codes(phrases["train"], codebook), to_codes(phrases["test"], codebook)
    chosen = rng.choice(len(Z_test), N_EXPLAIN, replace=False)
    Z_explain = Z_test[chosen]
    background = Z_train[rng.choice(len(Z_train), N_BACKGROUND, replace=False)]
    for name, (model, tokenizer) in LLMS.items():
        f = make_predictor(model, tokenizer, codebook, source)
        xai_file = CACHE_DIR / f"xai_{name.lower()}_{source.lower()}.npz"
        if xai_file.exists():
            cached = np.load(xai_file)
            shap_vals, lime_vals, shap_vals2, lime_vals2 = (cached[k] for k in ["shap", "lime", "shap2", "lime2"])
            shap_time, lime_time = float(cached["shap_time"]), float(cached["lime_time"])
        else:
            start = time.time()
            shap_vals = shap_explain(f, Z_explain, background, SEED)
            shap_time = (time.time() - start) / N_EXPLAIN
            start = time.time()
            lime_vals = lime_explain(f, Z_explain, Z_train, features, codebook, SEED)
            lime_time = (time.time() - start) / N_EXPLAIN
            shap_vals2 = shap_explain(f, Z_explain[:N_STABILITY], background, SEED + 1)
            lime_vals2 = lime_explain(f, Z_explain[:N_STABILITY], Z_train, features, codebook, SEED + 1)
            np.savez(xai_file, shap=shap_vals, lime=lime_vals, shap2=shap_vals2, lime2=lime_vals2,
                     shap_time=shap_time, lime_time=lime_time)
            finished_unit(f"SHAP/LIME for {name} on {source}")
        attn_frame = pd.DataFrame({"text_a": test_frame.values[chosen] if source == "PM" else "none",
                                   "text_b": "none" if source == "PM" else test_frame.values[chosen], "label": 0})
        attn_vals = feature_attention(model, tokenizer, attn_frame, source, features)
        XAI_LOCAL[(name, source)] = {"shap": shap_vals, "lime": lime_vals, "attention": attn_vals,
                                     "texts": to_texts(Z_explain, codebook), "prob": f(Z_explain)}
        global_imp = pd.DataFrame({"model": name, "source": source, "feature": features,
                                   "shap": np.abs(shap_vals).mean(axis=0), "lime": np.abs(lime_vals).mean(axis=0),
                                   "attention": attn_vals.mean(axis=0)})
        XAI_GLOBAL.append(global_imp)
        random_attr = rng.rand(*shap_vals.shape)
        for method, attr, runtime, stability in [("SHAP", shap_vals, shap_time, mean_rank_corr(shap_vals[:N_STABILITY], shap_vals2)),
                                                 ("LIME", lime_vals, lime_time, mean_rank_corr(lime_vals[:N_STABILITY], lime_vals2)),
                                                 ("Attention", attn_vals, np.nan, 1.0),
                                                 ("Random", random_attr, np.nan, np.nan)]:
            XAI_QUALITY.append({"model": name, "source": source, "method": method,
                                **{f"fidelity_top{k}": deletion_drop(f, Z_explain, attr, Z_train, k, rng) for k in (1, 2, 3)},
                                "stability_spearman": stability, "seconds_per_instance": runtime})
        XAI_QUALITY[-4]["agreement_with_LIME"] = spearmanr(global_imp["shap"], global_imp["lime"])[0]
        XAI_QUALITY[-4]["agreement_with_attention"] = spearmanr(global_imp["shap"], global_imp["attention"])[0]
        XAI_QUALITY[-3]["agreement_with_attention"] = spearmanr(global_imp["lime"], global_imp["attention"])[0]
        print(f"{name} / {source}: SHAP {shap_time:.2f}s and LIME {lime_time:.2f}s per instance")

xai_global = pd.concat(XAI_GLOBAL, ignore_index=True)
xai_quality = pd.DataFrame(XAI_QUALITY)
xai_global.to_csv(TAB_DIR / "16_xai_global_importance.csv", index=False)
xai_quality.to_csv(TAB_DIR / "17_xai_quality.csv", index=False)
print(xai_quality.round(3).to_string())

# %% [markdown]
# ### 11.1 XAI visualisations
# **Figure 19**: global importance (mean |SHAP|, mean |LIME| and attention share, each normalised to sum to 1).
# **Figure 20**: local SHAP and LIME explanations of one ransomware record per source for the best model.
# **Figure 21**: fidelity (deletion) curves. A token-level SHAP text plot is also saved as HTML.

# %%
for source in ["UGRansome", "PM"]:
    part = xai_global[xai_global["source"] == source]
    fig, axes = plt.subplots(1, len(LLMS), figsize=(6 * len(LLMS), 0.45 * part["feature"].nunique() + 2), squeeze=False)
    for ax, name in zip(axes[0], LLMS):
        m = part[part["model"] == name].set_index("feature")[["shap", "lime", "attention"]]
        (m / m.sum()).sort_values("shap").plot.barh(ax=ax, color=["#2a6f97", "#e9c46a", "#9aa5b1"])
        ax.set_title(f"{name}: global feature importance ({source})")
        ax.set_xlabel("normalised importance")
    save_fig(f"19_global_importance_{source.lower()}")

fig, axes = plt.subplots(2, 2, figsize=(15, 9))
for i, source in enumerate(["UGRansome", "PM"]):
    local = XAI_LOCAL[(best_name, source)]
    k = int(np.argmax(local["prob"]))
    names = local["texts"][k].split(" | ")
    for j, method in enumerate(["shap", "lime"]):
        values = pd.Series(local[method][k], index=names).sort_values()
        axes[i, j].barh(values.index, values.values, color=np.where(values.values > 0, CLASS_PALETTE["Ransomware"], CLASS_PALETTE["Benign"]))
        axes[i, j].set_title(f"{best_name} {method.upper()} – {source} record (P(ransomware) = {local['prob'][k]:.2f})", fontsize=10)
        axes[i, j].tick_params(axis="y", labelsize=8)
save_fig("20_local_explanations")

fig, axes = plt.subplots(2, len(LLMS), figsize=(5 * len(LLMS), 8), squeeze=False)
for i, source in enumerate(["UGRansome", "PM"]):
    for j, name in enumerate(LLMS):
        part = xai_quality[(xai_quality["source"] == source) & (xai_quality["model"] == name)]
        for _, r in part.iterrows():
            axes[i, j].plot([1, 2, 3], [r["fidelity_top1"], r["fidelity_top2"], r["fidelity_top3"]], "o-", label=r["method"])
        axes[i, j].set_title(f"{name} – {source}: deletion fidelity")
        axes[i, j].set_xlabel("top-k features replaced")
        axes[i, j].set_ylabel("confidence drop")
        axes[i, j].legend(fontsize=8)
save_fig("21_xai_fidelity")

try:
    for source, texts in [("UGRansome", ugr_text["test"]), ("PM", pm_text["test"])]:
        explainer = shap.Explainer(lambda t: np.column_stack([1 - predict_texts(best_model, best_tokenizer, t, source),
                                                              predict_texts(best_model, best_tokenizer, t, source)]),
                                   shap.maskers.Text(best_tokenizer), output_names=list(LABELS.values()))
        values = explainer(list(texts.values[:2]), max_evals=300 if not FAST_DEV_RUN else 50, silent=True)
        (FIG_DIR / f"22_shap_token_text_{source.lower()}.html").write_text(shap.plots.text(values[:, :, 1], display=False))
    print("Token-level SHAP text plots saved as HTML.")
except Exception as error:
    print("Token-level SHAP text plot skipped:", error)

# %% [markdown]
# ### 11.2 XAI-guided model enhancement
# SHAP is used to improve the framework, not only to explain it. Features are ranked by their mean |SHAP| over
# the three LLMs, and the smallest set of features that carries at least 90% of the total SHAP importance is
# kept. (1) Every fine-tuned LLM is re-evaluated on the full test set with the low-importance phrases removed
# from its input: shorter inputs mean fewer tokens and faster inference. (2) A Random Forest is retrained on the
# same phrase codes with all features and with the SHAP-selected features only, to check whether the removed
# features were really unnecessary. **Figure 24** compares the results.

# %%
ENHANCE = []
for source, phrases, splits, features in [("UGRansome", ugr_phrases, ugr_splits, UGR_TEXT_FEATURES),
                                          ("PM", pm_phrases, pm_splits, PM_NUM)]:
    share = xai_global[xai_global["source"] == source].groupby("feature")["shap"].mean()
    share = (share / share.sum()).sort_values(ascending=False)
    top = share.index[:int(np.searchsorted(share.cumsum().values, 0.9)) + 1]
    kept = [f for f in features if f in top]
    print(f"{source}: keep {len(kept)}/{len(features)} features {kept}; removed {[f for f in features if f not in top]}")
    labels = splits["test"]["label"].values
    for variant, cols in [("all features", features), ("SHAP-selected features", kept)]:
        text = phrases_to_text(phrases["test"][cols])
        frame = pd.DataFrame({"text_a": text.values if source == "PM" else "none",
                              "text_b": "none" if source == "PM" else text.values, "label": labels})
        for name, (model, tokenizer) in LLMS.items():
            start = time.time()
            prob, _ = llm_predict(model, tokenizer, frame)
            seconds = time.time() - start
            tokens = float(encode(tokenizer, model, frame)["attention_mask"].sum(dim=1).float().mean())
            ENHANCE.append({"source": source, "model": name, "input": variant, "features": len(cols), "mean_tokens": tokens,
                            "f1_macro": f1_score(labels, prob >= 0.5, average="macro"), "roc_auc": roc_auc_score(labels, prob),
                            "infer_time_s": seconds})
        codebook = codebook_for(phrases, cols)
        forest = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
        forest.fit(to_codes(phrases["train"], codebook), splits["train"]["label"].values)
        prob = forest.predict_proba(to_codes(phrases["test"], codebook))[:, 1]
        ENHANCE.append({"source": source, "model": "Random Forest (phrase codes)", "input": variant, "features": len(cols),
                        "mean_tokens": np.nan, "f1_macro": f1_score(labels, prob >= 0.5, average="macro"),
                        "roc_auc": roc_auc_score(labels, prob), "infer_time_s": np.nan})

enhancement = pd.DataFrame(ENHANCE)
enhancement.to_csv(TAB_DIR / "20_xai_enhancement.csv", index=False)
print(enhancement.round(4).to_string())

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for i, source in enumerate(["UGRansome", "PM"]):
    for j, (metric, title) in enumerate([("f1_macro", "test macro-F1"), ("mean_tokens", "mean input tokens")]):
        part = enhancement[enhancement["source"] == source].dropna(subset=[metric])
        sns.barplot(data=part, x="model", y=metric, hue="input", ax=axes[i, j], palette=["#9aa5b1", "#2a6f97"])
        axes[i, j].set_title(f"{source}: {title} with all vs SHAP-selected features")
        axes[i, j].set_xlabel("")
        axes[i, j].tick_params(axis="x", labelsize=8)
        axes[i, j].legend(fontsize=8, loc="lower right")
save_fig("24_xai_enhancement")

# %% [markdown]
# ## 12. Final comparison of all models
# **Figure 23** summarises macro-F1 and ROC-AUC of every model on both test sets; the full table (with
# accuracy, precision, recall, F1 and training/inference time) is saved to `outputs/tables/12_all_results.csv`.

# %%
results = pd.DataFrame(RESULTS)
results.to_csv(TAB_DIR / "12_all_results.csv", index=False)
summary = results.pivot_table(index=["family", "model"], columns="dataset", values=["f1_macro", "roc_auc"]).round(4)
summary.to_csv(TAB_DIR / "18_summary_pivot.csv")
print(summary.to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, metric in zip(axes, ["f1_macro", "roc_auc"]):
    order = results.groupby("model")[metric].mean().sort_values().index
    sns.barplot(data=results, y="model", x=metric, hue="dataset", order=order, ax=ax, palette=["#2a6f97", "#e76f51"])
    ax.set_xlim(max(0.0, results[metric].min() - 0.1), 1.0)
    ax.set_title(f"Test {metric.replace('_', ' ')} of all models")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
save_fig("23_model_comparison")
