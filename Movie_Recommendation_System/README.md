# MASH – Movie Recommendation, Rating Bias & User Preference Mining System

Data Mining course project, Hyderabad Institute for Technology and Management Sciences (HITMS).
Group MASH: Syed Saad Hussain (Team Leader), Ahmed Mujtaba, Huzaifa Baig, Abdul Mughees Khan.

> **Project stage: proposal.** This folder holds the working prototype and the preliminary
> experiments that support the proposal report. It is not a finished project: tuning, the
> remaining robustness experiments and further models are still planned (see the report,
> Sections 9 and 11).

## What is in the project

| Path | Purpose |
|---|---|
| `dataset/` | MovieLens Latest Small (GroupLens): `movies.csv`, `ratings.csv`, `tags.csv`, `links.csv` |
| `notebooks/Movie_Recommendation.ipynb` | Original analysis and evaluation notebook (unchanged) |
| `app/flask_app.py` | Flask web application (12 pages) |
| `app/recsys.py` | Recommendation logic: popularity, weighted rating, user-based collaborative filtering, cold-start helpers |
| `app/templates/`, `app/static/chart.umd.js` | Jinja2 templates; Chart.js 4.4.1 is bundled locally (pinned, works offline) |
| `app/streamlit_backup.py` (`app/app.py` is an identical copy) | Earlier Streamlit prototype |
| `evaluation/evaluate.py` | Reproducible experiments: baselines, collaborative filtering, five seeds, k sweep, whole-catalogue top-N, cold start |
| `evaluation/error_analysis.py` | Residuals and errors by user activity, movie popularity, genre and neighbour support; worst predictions |
| `evaluation/robustness.py` | Mean-centred/Pearson similarity, support and relevance thresholds, split strategies, training size, removed/noisy ratings, light vs heavy users |
| `evaluation/data_quality.py` | Prints the data-quality audit reported in the proposal |
| `outputs/` | Saved results (`evaluation_results.json`, `robustness_results.json`, `error_analysis.json`, CSV tables, `figures/`, an example recommendation list) |
| `requirements.txt` | Python dependencies |

The CSV files in the project root are duplicates of `dataset/`; the code only reads `dataset/`.

## Setup

Tested on Python 3.12.3 (the notebook was written on Python 3.13).

```bash
cd Movie_Recommendation_System
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

## Run the web application

```bash
python app/flask_app.py
```

Open http://127.0.0.1:5000. Chart.js is bundled in `app/static/`, so the dashboard works offline.
An unknown user id shows a warning and falls back to the first user.
The server runs with debug on and is for local demonstration only.

### Pages and the seven minimum modules

| Module | Page |
|---|---|
| 1. Dataset Explorer | `/explorer` |
| 2. User/Genre Insights | `/preferences`, `/dashboard`, `/bias` |
| 3. Recommendation Engine | `/engine` |
| 4. Personalised Top-N list | `/recommendations` |
| 5. Method Comparison | `/compare` |
| 6. Cold-Start Demonstration | `/cold-start` |
| 7. Feedback Capture Mock-up | `/feedback` (kept in memory only, not saved, does not change recommendations) |

Also: `/` (home), `/popularity`, `/about`.

## Run the experiments

```bash
python evaluation/data_quality.py     # data-quality audit (seconds)
python evaluation/evaluate.py         # about 1 minute; writes outputs/evaluation_results.json
python evaluation/error_analysis.py   # seconds; writes outputs/error_analysis.json, error_examples.csv, figures/
python evaluation/robustness.py       # about 5 minutes; writes outputs/robustness_results.json
```

Every model in `evaluate.py` is fitted on the training split only. Seeds: 42, 7, 13, 21, 99.
The `/compare` page reads `outputs/evaluation_results.json`; run the script first if the file is missing.

## Run the notebook

```bash
cd notebooks
jupyter notebook Movie_Recommendation.ipynb
```

Expected seed-42 output: MAE 0.7493, RMSE 0.969, Precision@10 0.6558, Recall@10 0.6866.
The notebook was cleaned (duplicates removed, cells re-ordered) and runs top to bottom with
`Kernel -> Restart & Run All` (executed with no errors; the Precision/Recall cell takes about 30 seconds).

## Preliminary results (see the proposal report for details and caveats)

* Rating prediction (five seeds): CF MAE 0.7456 ± 0.0036; global mean 0.8283; item mean 0.7510;
  user mean 0.7358. CF beats the global mean and item mean but not the user mean.
* Top-10 over the whole catalogue: popularity has higher Precision@10 than CF (0.120 vs 0.042);
  CF covers 8.4% of the catalogue versus 0.6% for popularity.
* Mean-centred cosine similarity lowers MAE to 0.665 (Pearson 0.664) - better than the user-mean baseline (0.736).
  The Flask engine still uses the plain cosine model (porting the centred model is future work).
* Cold start (simulated new users): popularity beats the CF fold-in at 5, 10 and 20 known ratings.
* Precision@10 / Recall@10 in the notebook protocol are computed inside each user's held-out
  ratings, not over the whole catalogue.

## Known limitations

Small development dataset (610 users); k and the support threshold are not tuned; the Flask engine is not
mean-centred; item-based and matrix-factorisation models are not implemented; the feedback page is a
mock-up; the five related-work papers still need full-text verification by the group.

## Data licence and citation

MovieLens Latest Small, GroupLens Research, University of Minnesota. Research use only, no commercial
use, no implied endorsement by GroupLens. Cite: Harper, F. M., & Konstan, J. A. (2015). The MovieLens
datasets: History and context. *ACM Transactions on Interactive Intelligent Systems, 5*(4), Article 19.
https://doi.org/10.1145/2827872
