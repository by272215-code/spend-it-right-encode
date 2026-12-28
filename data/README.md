# Data

## Source actually used

- **Trending YouTube Video Statistics** by Mitchell J (Kaggle: `datasnaek/youtube-new`),
  collected with the YouTube API, **CC0: Public Domain**.
  https://www.kaggle.com/datasets/datasnaek/youtube-new
- We use only the India file, `INvideos.csv` (37,352 daily trending rows).
  A video that trends on several days is kept **once, at its first trending
  appearance**, giving **16,307 unique real posts** from **1,422 creators**,
  published 2017-05-27 to 2018-06-13.
- Columns used: category, publish time, title/description/tags (only lengths
  and counts are kept), views, likes, dislikes, comment count,
  comments/ratings-disabled flags. Channel names are hashed to anonymised
  creator IDs (`Cxxxxxxxx`) in `data/processed/posts_anonymized.csv`;
  titles and descriptions are dropped there.

## A dataset we rejected

We first downloaded the Kaggle "Instagram Analytics Dataset"
(`kundanbedmutha/instagram-analytics-dataset`, CC BY 4.0, 29,999 rows).
Inspection showed 20 accounts with about 1,500 posts each in one year,
near-uniform content categories, constant follower counts and uniformly
distributed "followers gained" - patterns consistent with synthetic data.
The problem statement requires training on real posts, so we did **not**
use it and do not claim it as real.

## Limitations (stated in the UI and report)

- Trending-only: every post already trended, so predictions are optimistic
  for a typical, non-trending post.
- Old (2017-18) India data; creator behaviour and prices have changed since.
- No subscriber/follower counts. Creator size is proxied by the median views
  of their prior posts in this data.
- Views/engagement are measured at first trending appearance, not after a
  fixed window, so older posts had longer to accumulate numbers.
- Creator prices in the planner are **simulated** (Rs 0.25 per predicted
  view, rounded to Rs 5,000, capped at Rs 4,00,000 per post) and labelled
  as simulated everywhere they appear.

## Reproduce

`python train.py` downloads the CC0 dataset from Kaggle's public endpoint if
`data/raw/INvideos.csv` is missing, rebuilds the anonymised posts file,
retrains the models and rewrites `results/metrics.json` + `results/RESULTS.md`.
