# Ransomware Detection Using LLM and XAI Techniques (Assignment 4)

Advanced Machine Learning Framework (AMLF): dual-source fine-tuning of BERT, RoBERTa and DeBERTa on the
UGRansome (network traffic) and Process Memory (PM) datasets, explained with SHAP and LIME.

## Layout
| Path | Content |
|---|---|
| `notebooks/AMLF_ransomware_LLM_XAI.ipynb` | Main notebook (submission) – generated from `amlf_pipeline.py` |
| `notebooks/amlf_pipeline.py` | Same code as a plain Python script with `# %%` cells |
| `data/raw/` | Original `UGRansome.csv` and `PM.csv` |
| `data/processed/Ndumiso_Mthethwa_preprocessed_NCF_data.csv` | Final preprocessed dataset |
| `outputs/figures/`, `outputs/tables/` | Every figure and table produced by the notebook |
| `docs/` | Report draft and line-by-line code explanation |
| `tools/` | Helper scripts (notebook conversion, document builders) |

## Running in Google Colab (GPU)
1. Runtime → Change runtime type → **T4 GPU**.
2. In the first cell:
   ```python
   !git clone -b claude/brave-hawking-c8n4ad https://github.com/NadMthethwa/DataSci_Assignement4.git
   %cd DataSci_Assignement4
   ```
   (or upload the repository folder to Colab/Drive and `%cd` into it).
3. Open `notebooks/AMLF_ransomware_LLM_XAI.ipynb` (File → Open notebook → GitHub/Upload) or run
   `%run notebooks/amlf_pipeline.py` from the repository root. Run all cells (about 30–45 minutes on a T4).
4. Download `outputs/` and `data/processed/` (e.g. `!zip -r results.zip outputs data/processed` then download).

Optional environment variables: `AMLF_FAST_DEV_RUN=1` (tiny subsets, 1 epoch – for checking the code on CPU),
`AMLF_CHECKPOINT_DIR=/path` (load the three models from local folders `bert/`, `roberta/`, `deberta/`).

## Rebuilding the documents
```bash
python tools/py_to_ipynb.py notebooks/amlf_pipeline.py notebooks/AMLF_ransomware_LLM_XAI.ipynb
python tools/build_code_explanation.py
python tools/build_report.py
```
