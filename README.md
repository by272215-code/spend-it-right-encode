<<<<<<< HEAD
# Spend It Right — AI-native creator campaign planner

EnCode 2027 (IIT Guwahati, UDGAM) Round 1 prototype for the Live2.ai problem
statement "Spend It Right". A brand manager types one sentence and a budget;
the system returns a spending plan — who to back, how much to spend on each,
what result to expect, why, what was given up, and what could prove it wrong —
and replans when the manager pushes back ("Cut the budget to Rs 6,00,000",
"Why not this creator?", remove a creator).

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py   # downloads CC0 data if needed, trains models, writes results/
.venv/bin/python app.py     # http://127.0.0.1:5000
```

The trained model (`models/models.pkl`) and anonymised posts are already in
the repo, so `app.py` works without retraining. For deployment set `PORT`.

## How it works

```mermaid
flowchart LR
    A[Manager: one-sentence goal + budget] --> B[Rule-based goal parser<br/>product, audience, categories, budget]
    B --> C[Trend Scout<br/>category momentum, last 12 vs prior 12 weeks]
    B --> D[Influencer Intel<br/>trained gradient-boosting model<br/>predicted engagement + 80% range]
    B --> E[Campaign Auditor<br/>trust checks on real post history]
    C --> F[Budget optimizer<br/>engagement per simulated rupee,<br/>trust/trend/fit adjusted, caps + reserve]
    D --> F
    E --> F
    F --> G[One clear plan: creators, spend,<br/>expected range, reasons, risks, trade-offs]
    G -->|push back: cut budget / why not / remove| F
```

- **Influencer Intel** is a HistGradientBoosting regressor trained on
  **16,307 real India trending YouTube posts** (CC0, see `data/README.md`),
  predicting engagement (likes + comments); a second model predicts views,
  and quantile models give an 80% range. Features use only pre-post
  information plus the creator's prior posts. The plan genuinely changes
  when predictions or the budget change.
- **Trend Scout** measures each category's recent momentum (weekly median
  engagement slope + volume change).
- **Campaign Auditor** flags unusual like/comment rates, dislike share,
  volatility and disabled comments. Flags are checks, not accusations.
- **Goal parsing is rule-based and labelled as such.** No LLM invents any
  number: every figure comes from the model, the data, the manager's budget,
  or a labelled simulated price (Rs 0.25 per predicted view).
- Creator names are hidden (Creator A, B, ... plus a hashed ID).

## Honest evaluation

Time split: train before 2018-04-01 (11,781 posts), test on later posts
(4,526). Full detail in `results/RESULTS.md`; headline:

| Method | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Trained model | 7,895 | 39,932 | 0.431 |
| Creator's own recent median | 8,179 | 40,059 | 0.427 |
| Category median | 13,183 | 53,695 | -0.029 |

80% interval coverage on test posts: **73.4%** (ranges are wide; engagement
is hard to pin down). LLM-guess baseline: **pending, not run** — no LLM
numbers are claimed. Plan back-test at a simulated Rs 10,00,000 budget:
our picks' actual test-period engagement 896,772 vs 374,317 for simply
backing the biggest creators (simulated prices; see RESULTS.md).

## Limits

Trending-only, 2017-18 India data; no subscriber counts (size proxied by
prior median views); outcomes measured at first trending appearance;
simulated prices. See `data/README.md` and `report/report.md`.

## Files

- `app.py` — Flask server (`/`, `/api/plan`, `/api/health`, `/api/metrics`)
- `planner.py` — goal parser, three agents, optimizer
- `train.py` — data download/processing, training, evaluation
- `templates/`, `static/` — manager-facing UI
- `data/processed/posts_anonymized.csv` — anonymised real posts
- `models/models.pkl`, `results/` — trained models and metrics
- `report/report.md` — 5-page report draft
=======
# spend-it-right-encode
 AI-native creator campaign planner for EnCode 2027 (IIT Guwahati UDGAM) — type a goal and budget, get a creator spending plan with expected engagement ranges, reasons and risks.
>>>>>>> fd92527b3b0ebe6bc7f62ddc0ca3ddd0e698fa9f
