# Results - Influencer Intel (honest evaluation)

- Real posts used: **16,307** unique India trending YouTube videos from **1,422** creators, 2017-05-27 to 2018-06-13 (first trending appearance per video).
- Time split: train on posts before 2018-04-01 (11,781), test on later posts (4,526). Creator history features use prior posts only.
- Target: engagement = likes + comments. Views modelled separately.

| Method | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Trained model (HistGradientBoosting) | 7,895 | 39,932 | 0.431 |
| Baseline: creator's own recent median | 8,179 | 40,059 | 0.427 |
| Baseline: category median | 13,183 | 53,695 | -0.029 |
| Baseline: naive heuristic (documented, not an LLM) | 13,171 | 53,665 | -0.028 |

- Views model: MAE 253,581, RMSE 968,939, R2 0.287.
- 80% prediction interval coverage on test posts: **73.4%** (median high/low width ratio 4.8x - engagement is genuinely hard to pin down, so ranges are wide).
- LLM-guess baseline: **pending**. It has not been run, so no LLM numbers are claimed anywhere.

## Plan back-test (test period, simulated Rs 10,00,000 budget)

- Our picks: spent Rs 896,243 (simulated), 14 posts, actual engagement 896,772.
- Biggest creators (highest prior median views): spent Rs 898,981 (simulated), 3 posts, actual engagement 374,317.
- Prices simulated at Rs 0.25 per prior median view, capped; actual engagement is the creator's median test-period engagement per post.

## Where it fails / limits

- Trending-only data: every post already trended, so predictions are optimistic for a typical post.
- Old data (2017-18, India) and no subscriber counts; creator size is proxied by prior median views.
- Views/engagement are measured at first trending appearance, not after a fixed window.
- Prices in the planner are simulated and labelled as such.
