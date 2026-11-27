# Causal AI for chemotherapy in ER-negative breast cancer

AIN4311 project. Two questions on the METABRIC data (cBioPortal):

1. **Prediction:** who has a higher risk of death? (Cox, XGBoost, SHAP)
2. **Causal effect:** how does chemotherapy change five-year survival in ER-negative patients?
   (propensity score, overlap weights, weighted Kaplan–Meier, Cox standardisation)

## Files
| File | What it does |
|---|---|
| `data.py` | downloads the data, cleans it, builds the cohorts |
| `predict.py` | Sub-system 1: Cox, XGBoost, evaluation, SHAP |
| `causal.py` | Sub-system 2: propensity score, weights, balance, effect estimates, checks |
| `run.py` | runs everything and writes `results/` |

## Run
```
pip install -r requirements.txt
python run.py
```
The first run downloads the data into `data/` (about 14 MB). The full run takes about 10–40 minutes,
most of it for the 1,000 bootstrap resamples.

## Main result (first round)
| | Five-year survival difference (chemo − no chemo) |
|---|---|
| Naive | −0.135 (−0.220 to −0.051) |
| Overlap-weighted (main) | −0.008 (−0.144 to 0.121) |

The apparent harm of chemotherapy disappears after adjustment, but the estimate is too imprecise for a conclusion.
For education only, not medical advice.
