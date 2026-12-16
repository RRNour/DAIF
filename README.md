# DAIF: Counterfactual Auditability of LLM Leaderboards

Information Limits of Counterfactual Auditability in LLM Leaderboards

Redhwan Nour

This repository contains the research code, derived numerical results, verification records, and figures for the DAIF study. It is independent of any publication venue. The study examines how retaining judge identities across comparisons affects the identifiability of leaderboard robustness under judge removal. The CSV files are detailed numerical outputs underlying the study. The original SVG and PNG figures are included.

## Chatbot Arena replay
Download the files from https://huggingface.co/datasets/potsawee/chatbot-arena-llm-judges/tree/main. Use the folder layout below (keep original filenames, not browser-renamed `.txt` copies):

```
DATA/
  train.single-turn.json
  llm-judges/            # 17 JSONL files
  llm-judges-reversed/   # 17 JSONL files
```

Use Python with `numpy`, `pandas`, `scipy`, `matplotlib`. Tested locally with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8. From this package directory:

```
python -m pip install -r requirements.txt
python test_theorems.py
python build_chatbot.py /path/to/DATA replay
python leaderboard_report.py /path/to/DATA replay replay/daif_arena_arrays.npz
python verify_chatbot.py /path/to/DATA replay replay/daif_arena_arrays.npz
python plot_linkage.py replay/chatbot_recheck.csv ibm_verified/ibm_arrow_hierarchy.csv replay
```

The loader checks all 35 raw file hashes, IDs, judge identity, labels and orientation. The supplied outputs include the six certificate counts, variance and BT checks, and pairwise/rank reports. The figure script combines Chatbot and IBM. Raw data and temporary arrays are intentionally excluded; they must be obtained from the sources.

## IBM replay
Open `DAIF_IBM_PyArrow_Verification.ipynb` in Colab and Run all on CPU. The notebook fetches the public files, checks SHA-256 and eight field fingerprints per file, validates the 24 certificate counts, and exports a PASS archive. `ibm_verified/` contains the actual returned standard-reader run; `ibm_strict_replay.py` is the implementation used in the notebook. No local PyArrow rerun is claimed for v0.4.

The paper uses fixed-panel finite-data guarantees. The source datasets remain subject to their respective access and reuse terms. This repository does not redistribute the raw datasets.

The computational tests and archived output labels retain their original identifiers.

## Citation

Redhwan Nour. *Information Limits of Counterfactual Auditability in LLM Leaderboards*. Research reproducibility materials (2026).

## Reuse

No new software license has been assigned in this package; contact the author for reuse permissions. Third-party datasets are governed by their own terms.
