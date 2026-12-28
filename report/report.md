# Spend It Right — designing an AI-native way to plan creator campaigns

*EnCode 2027 Round 1 report draft (target: max 5 pages as PDF). Creator names
are hidden throughout. Simulated figures are labelled.*

## 1. The decision we are helping with

Brands pay creators before anyone knows whether the content will work.
Follower counts say little about attention, trends move, and some numbers
are inflated. Existing tools show more data and leave the decision to the
manager. Spend It Right starts from the manager's goal, not a search form:
*"We are launching a sunscreen for college students and we have Rs 10 lakh."*
It returns one clear plan — who to back, how much to spend on each, the
expected engagement as a range, why each creator was chosen, what was given
up, and what could prove the plan wrong. The manager can push back in plain
language ("Cut the budget to Rs 6,00,000", "Why not this creator?", remove a
creator) and the plan updates immediately.

## 2. Data

Live2.ai provides no data, so we use public data we are allowed to use:
**Trending YouTube Video Statistics** (Kaggle `datasnaek/youtube-new`, CC0,
collected via the YouTube API), India file only. Keeping each video once, at
its first trending appearance, gives **16,307 real posts from 1,422
creators**, published May 2017–June 2018, with category, publish time,
title/tags metadata, views, likes, dislikes and comment counts.

We rejected a popular Instagram analytics dataset after inspection suggested
it was synthetic (20 accounts × ~1,500 posts/year, uniform categories and
"followers gained"); the brief requires real posts, so we do not use it.

Limits: trending-only posts (predictions are optimistic for a typical post),
2017-18 India data, no subscriber counts (creator size is proxied by prior
median views), and outcomes measured at first trending appearance rather
than after a fixed window. Creator prices are simulated at Rs 0.25 per
predicted view and labelled as such.

## 3. The three agents

- **Trend Scout** — for each category, the slope of weekly median engagement
  over the last 12 weeks plus posting-volume change versus the prior 12
  weeks. Output: growing / steady / cooling, used as a bounded adjustment.
- **Influencer Intel** — HistGradientBoosting regressors trained by us:
  engagement (likes + comments), views, and 10th/90th-percentile quantile
  models for an 80% range. Features are known before posting (category,
  planned slot, title/tag shape) plus the creator's prior-post history
  (expanding medians, last post, volatility, same-category share). Current
  views/likes and the publish-to-trending gap are excluded as leakage.
- **Campaign Auditor** — trust score from like/comment rates versus category
  norms, dislike share, post-to-post volatility and disabled comments.
  Flags are phrased as checks to verify, never accusations.

Agents can disagree — e.g. a growing category whose creator's numbers look
unusual. The optimizer then reduces that creator's effective value via the
trust adjustment instead of silently dropping them, and the UI explains the
disagreement in plain language.

## 4. From goal to plan

A transparent rule-based parser maps the goal sentence to a product type,
audience, primary/adjacent creator categories and any budget mentioned.
(No LLM invents numbers; an LLM could later replace the parser, but every
figure must still come from the model, data, manager or labelled simulation.)
Candidates are creators with at least 5 past posts and enough category fit.
The optimizer ranks by predicted engagement per simulated rupee, adjusted
for trust, trend and category fit (primary-category creators are strongly
preferred), then greedily buys up to 2 posts per creator, caps any creator
at 35% of the budget, and keeps 10% in reserve for a second wave.

## 5. Do the predictions work? (honest checks)

Time split: train on posts before 1 Apr 2018 (11,781), test on later posts
(4,526), using only prior-post history as features.

| Method (engagement) | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Trained model | 7,895 | 39,932 | 0.431 |
| Creator's own recent median | 8,179 | 40,059 | 0.427 |
| Category median | 13,183 | 53,695 | -0.029 |
| Naive heuristic (documented) | 13,171 | 53,665 | -0.028 |

The model beats the creator-median baseline modestly on MAE/RMSE/R2 and the
category baselines clearly; most of the signal is creator history, and we
say so. The 80% interval covered **73.4%** of test outcomes — under-covering,
with a median high/low width ratio of 4.8×, because engagement is genuinely
volatile. The LLM-guess baseline is **pending**; we claim no LLM numbers.

Plan back-test (test period, simulated Rs 10,00,000, simulated prices):
our picks bought 14 posts with actual median engagement totalling 896,772,
versus 3 posts and 374,317 for simply backing the biggest creators — the
efficiency ranking finds rising mid-size creators that follower-style
ranking misses. This depends on simulated prices and trending-only data.

## 6. What we would do next

Fresh, non-trending creator data with subscriber counts and real rate
cards; an LLM goal-understanding layer constrained to model/data figures;
calibrated intervals (conformal prediction); and a live pilot where early
post results reallocate the reserve. The prototype, training code and
results are reproducible from the GitHub repository (`train.py`, `app.py`).
