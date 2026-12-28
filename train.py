"""Train Influencer Intel on real, public YouTube trending posts (India).

Data: Kaggle "Trending YouTube Video Statistics" (datasnaek/youtube-new), CC0,
collected with the YouTube API. We use only INvideos.csv. A video that trends
on several days is kept once, at its first trending appearance.

Target: engagement = likes + comment_count at first trending appearance.
Views are modelled too, for the expected-views range shown to the manager.
Features use only information known before/at posting plus the creator's
*prior* posts (expanding history, shifted so the current post never leaks).
Excluded as leakage: current views/likes/dislikes/comments, engagement rate,
and the publish-to-trending gap (only known afterwards).
"""
import hashlib
import json
import math
import os
import pickle
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/datasnaek/youtube-new"
SPLIT_DATE = pd.Timestamp("2018-04-01", tz="UTC")


def ensure_data():
    os.makedirs(RAW, exist_ok=True)
    if os.path.exists(os.path.join(RAW, "INvideos.csv")):
        return
    print("Downloading dataset from Kaggle (CC0)...")
    zip_path = os.path.join(RAW, "youtube-new.zip")
    urllib.request.urlretrieve(KAGGLE_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for name in ("INvideos.csv", "IN_category_id.json"):
            z.extract(name, RAW)
    os.remove(zip_path)


def anon_id(channel_title):
    return "C" + hashlib.sha256(str(channel_title).encode()).hexdigest()[:8].upper()


def load_posts():
    ensure_data()
    df = pd.read_csv(os.path.join(RAW, "INvideos.csv"), low_memory=False)
    with open(os.path.join(RAW, "IN_category_id.json")) as f:
        cats = {int(i["id"]): i["snippet"]["title"] for i in json.load(f)["items"]}
    df["category"] = df["category_id"].map(cats).fillna("Other")
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")
    df["trending_date"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
    df = df.dropna(subset=["publish_time"]).sort_values("trending_date")
    df = df.drop_duplicates("video_id", keep="first")  # first trending appearance
    df = df.sort_values("publish_time").reset_index(drop=True)
    df["creator_id"] = df["channel_title"].map(anon_id)
    df["engagement"] = df["likes"].clip(lower=0) + df["comment_count"].clip(lower=0)
    return df


def add_features(df):
    df = df.copy()
    title = df["title"].fillna("")
    desc = df["description"].fillna("")
    tags = df["tags"].fillna("")
    df["title_len"] = title.str.len()
    df["title_words"] = title.str.split().str.len().fillna(0)
    df["title_caps_ratio"] = title.map(
        lambda t: (sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t))))
    df["title_has_digit"] = title.str.contains(r"\d").astype(int)
    df["title_has_exclaim"] = title.str.contains("!", regex=False).astype(int)
    df["title_has_question"] = title.str.contains("?", regex=False).astype(int)
    df["desc_len"] = desc.str.len()
    df["tags_count"] = tags.map(lambda t: 0 if t in ("", "[none]") else t.count("|") + 1)
    df["publish_hour"] = df["publish_time"].dt.hour
    df["publish_dow"] = df["publish_time"].dt.dayofweek
    df["comments_disabled"] = df["comments_disabled"].astype(str).str.lower().eq("true").astype(int)
    df["ratings_disabled"] = df["ratings_disabled"].astype(str).str.lower().eq("true").astype(int)
    df["log_views"] = np.log1p(df["views"].clip(lower=0))
    df["log_engagement"] = np.log1p(df["engagement"])
    df["like_rate"] = df["likes"] / df["views"].clip(lower=1)
    df["comment_rate"] = df["comment_count"] / df["views"].clip(lower=1)

    # Creator history from prior posts only (shifted expanding stats).
    g = df.groupby("creator_id", sort=False)
    df["prior_posts"] = g.cumcount()
    for src, dst in [("log_views", "prior_median_log_views"),
                     ("log_engagement", "prior_median_log_engagement"),
                     ("like_rate", "prior_like_rate"),
                     ("comment_rate", "prior_comment_rate")]:
        df[dst] = g[src].transform(lambda s: s.shift(1).expanding().median())
    df["prior_max_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding().max())
    df["prior_last_log_engagement"] = g["log_engagement"].shift(1)
    df["prior_last_log_views"] = g["log_views"].shift(1)
    df["prior_std_log_engagement"] = g["log_engagement"].transform(
        lambda s: s.shift(1).expanding().std())
    df["prior_mean_log_engagement"] = g["log_engagement"].transform(
        lambda s: s.shift(1).expanding().mean())
    same_cat = df.groupby(["creator_id", "category"], sort=False).cumcount()
    df["prior_same_category_share"] = same_cat / df["prior_posts"].clip(lower=1)
    prev_time = g["publish_time"].shift(1)
    df["days_since_prev"] = (df["publish_time"] - prev_time).dt.total_seconds() / 86400
    # Category history from prior posts only.
    cg = df.groupby("category", sort=False)
    df["cat_prior_median_log_engagement"] = cg["log_engagement"].transform(
        lambda s: s.shift(1).expanding().median())
    df["cat_prior_posts"] = cg.cumcount()
    return df


FEATURES = [
    "category_code", "publish_hour", "publish_dow", "title_len", "title_words",
    "title_caps_ratio", "title_has_digit", "title_has_exclaim",
    "title_has_question", "desc_len", "tags_count", "comments_disabled",
    "ratings_disabled", "prior_posts", "prior_median_log_views",
    "prior_median_log_engagement", "prior_max_log_views", "prior_like_rate",
    "prior_comment_rate", "days_since_prev", "cat_prior_median_log_engagement",
    "cat_prior_posts", "prior_last_log_engagement", "prior_last_log_views",
    "prior_std_log_engagement", "prior_mean_log_engagement",
    "prior_same_category_share",
]


def make_model(loss="squared_error", alpha=None):
    kwargs = dict(max_iter=400, learning_rate=0.06, max_depth=None,
                  max_leaf_nodes=31, min_samples_leaf=20, random_state=42)
    if loss == "quantile":
        kwargs.update(loss="quantile", quantile=alpha)
    return HistGradientBoostingRegressor(**kwargs)


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "median_absolute_error": float(np.median(np.abs(y_true - y_pred))),
    }


def main():
    df = add_features(load_posts())
    categories = sorted(df["category"].unique())
    cat_code = {c: i for i, c in enumerate(categories)}
    df["category_code"] = df["category"].map(cat_code)

    train = df[df["publish_time"] < SPLIT_DATE]
    test = df[df["publish_time"] >= SPLIT_DATE]
    print(f"Posts: {len(df)}  train(<{SPLIT_DATE.date()}): {len(train)}  test: {len(test)}")

    results = {"split_date": str(SPLIT_DATE.date()), "train_rows": len(train),
               "test_rows": len(test), "total_posts": len(df),
               "creators": int(df["creator_id"].nunique()),
               "date_min": str(df["publish_time"].min().date()),
               "date_max": str(df["publish_time"].max().date())}
    models = {}
    for target, label in [("log_engagement", "engagement"), ("log_views", "views")]:
        model = make_model().fit(train[FEATURES], train[target])
        pred = np.expm1(model.predict(test[FEATURES])).clip(min=0)
        actual = np.expm1(test[target])
        results[label] = {"model": metrics(actual, pred)}
        models[label] = model
        print(label, results[label]["model"])

    # Baselines for engagement (the headline target).
    actual = test["engagement"].to_numpy(dtype=float)
    creator_base = np.expm1(test["prior_median_log_engagement"]).to_numpy(dtype=float)
    cat_base = np.expm1(test["cat_prior_median_log_engagement"]).to_numpy(dtype=float)
    fallback = float(np.median(train["engagement"]))
    creator_base = np.where(np.isnan(creator_base), np.where(np.isnan(cat_base), fallback, cat_base), creator_base)
    cat_base = np.where(np.isnan(cat_base), fallback, cat_base)
    # Documented naive heuristic: category median scaled by nothing but a
    # fixed reel-style uplift for short titles. Labelled honestly; it is NOT
    # an LLM baseline (that check is still pending, see RESULTS.md).
    naive = cat_base * np.where(test["title_len"].to_numpy() <= 50, 1.1, 0.95)
    results["engagement"]["baseline_creator_recent_median"] = metrics(actual, creator_base)
    results["engagement"]["baseline_category_median"] = metrics(actual, cat_base)
    results["engagement"]["baseline_naive_heuristic"] = metrics(actual, naive)
    results["engagement"]["llm_baseline"] = "pending - not run; no LLM numbers are claimed"

    # 80% prediction interval from quantile models on log engagement.
    lo_model = make_model("quantile", 0.10).fit(train[FEATURES], train["log_engagement"])
    hi_model = make_model("quantile", 0.90).fit(train[FEATURES], train["log_engagement"])
    lo = np.expm1(lo_model.predict(test[FEATURES])).clip(min=0)
    hi = np.expm1(hi_model.predict(test[FEATURES])).clip(min=0)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    coverage = float(np.mean((actual >= lo) & (actual <= hi)))
    results["engagement"]["interval_80"] = {
        "coverage": coverage,
        "median_width_ratio_hi_over_lo": float(np.median((hi + 1) / (lo + 1))),
    }
    models["engagement_lo"], models["engagement_hi"] = lo_model, hi_model
    print("80% interval coverage:", coverage)

    # Plan back-test on the test period: same simulated budget, our picks
    # (predicted engagement per simulated rupee) vs the biggest creators
    # (highest prior median views). Prices are simulated from prior views.
    bt = test[test["prior_posts"] >= 3].copy()
    bt["pred_engagement"] = np.expm1(models["engagement"].predict(bt[FEATURES])).clip(min=0)
    bt["sim_price"] = (np.expm1(bt["prior_median_log_views"]) * 0.25).clip(5000, 400000)
    agg = bt.groupby("creator_id").agg(
        pred=("pred_engagement", "median"), price=("sim_price", "median"),
        prior_views=("prior_median_log_views", "median"),
        actual=("engagement", "median"), test_posts=("engagement", "size")).reset_index()

    def greedy(frame, sort_col):
        frame = frame.sort_values(sort_col, ascending=False)
        budget, spent, gained, picks = 1_000_000, 0.0, 0.0, 0
        for _, r in frame.iterrows():
            posts = 0
            while posts < 2 and spent + r["price"] <= budget * 0.9:
                spent += r["price"]; gained += r["actual"]; posts += 1; picks += 1
        return {"spent_simulated_inr": float(spent), "posts_bought": picks,
                "actual_engagement_of_bought_posts": float(gained)}

    agg["efficiency"] = agg["pred"] / agg["price"]
    results["plan_backtest"] = {
        "budget_simulated_inr": 1_000_000,
        "eligible_creators": int(len(agg)),
        "our_picks": greedy(agg, "efficiency"),
        "biggest_creators": greedy(agg, "prior_views"),
        "note": "Prices simulated at Rs 0.25 per prior median view, capped; "
                "actual engagement is the creator's median test-period engagement per post.",
    }
    print("plan backtest", results["plan_backtest"])

    # Save artefacts.
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "data", "processed"), exist_ok=True)
    with open(os.path.join(ROOT, "models", "models.pkl"), "wb") as f:
        pickle.dump({"models": models, "features": FEATURES,
                     "categories": categories, "cat_code": cat_code}, f)
    keep = ["creator_id", "category", "publish_time", "views", "likes",
            "dislikes", "comment_count", "engagement", "title_len",
            "tags_count", "comments_disabled"]
    df[keep].to_csv(os.path.join(ROOT, "data", "processed", "posts_anonymized.csv"), index=False)
    with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    write_results_md(results)
    print("Saved models, metrics, anonymized posts.")


def fmt(n):
    return f"{n:,.0f}"


def write_results_md(r):
    e = r["engagement"]
    lines = [
        "# Results - Influencer Intel (honest evaluation)",
        "",
        f"- Real posts used: **{fmt(r['total_posts'])}** unique India trending YouTube videos "
        f"from **{fmt(r['creators'])}** creators, {r['date_min']} to {r['date_max']} "
        "(first trending appearance per video).",
        f"- Time split: train on posts before {r['split_date']} ({fmt(r['train_rows'])}), "
        f"test on later posts ({fmt(r['test_rows'])}). Creator history features use prior posts only.",
        "- Target: engagement = likes + comments. Views modelled separately.",
        "",
        "| Method | MAE | RMSE | R2 |",
        "|---|---:|---:|---:|",
    ]
    for name, key in [("Trained model (HistGradientBoosting)", "model"),
                      ("Baseline: creator's own recent median", "baseline_creator_recent_median"),
                      ("Baseline: category median", "baseline_category_median"),
                      ("Baseline: naive heuristic (documented, not an LLM)", "baseline_naive_heuristic")]:
        m = e[key]
        lines.append(f"| {name} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {m['r2']:.3f} |")
    v = r["views"]["model"]
    lines += [
        "",
        f"- Views model: MAE {fmt(v['mae'])}, RMSE {fmt(v['rmse'])}, R2 {v['r2']:.3f}.",
        f"- 80% prediction interval coverage on test posts: "
        f"**{e['interval_80']['coverage'] * 100:.1f}%** "
        f"(median high/low width ratio {e['interval_80']['median_width_ratio_hi_over_lo']:.1f}x - "
        "engagement is genuinely hard to pin down, so ranges are wide).",
        "- LLM-guess baseline: **pending**. It has not been run, so no LLM numbers are claimed anywhere.",
        "",
        "## Plan back-test (test period, simulated Rs 10,00,000 budget)",
        "",
        f"- Our picks: spent Rs {fmt(r['plan_backtest']['our_picks']['spent_simulated_inr'])} (simulated), "
        f"{r['plan_backtest']['our_picks']['posts_bought']} posts, actual engagement "
        f"{fmt(r['plan_backtest']['our_picks']['actual_engagement_of_bought_posts'])}.",
        f"- Biggest creators (highest prior median views): spent Rs "
        f"{fmt(r['plan_backtest']['biggest_creators']['spent_simulated_inr'])} (simulated), "
        f"{r['plan_backtest']['biggest_creators']['posts_bought']} posts, actual engagement "
        f"{fmt(r['plan_backtest']['biggest_creators']['actual_engagement_of_bought_posts'])}.",
        f"- {r['plan_backtest']['note']}",
        "",
        "## Where it fails / limits",
        "",
        "- Trending-only data: every post already trended, so predictions are optimistic for a typical post.",
        "- Old data (2017-18, India) and no subscriber counts; creator size is proxied by prior median views.",
        "- Views/engagement are measured at first trending appearance, not after a fixed window.",
        "- Prices in the planner are simulated and labelled as such.",
    ]
    with open(os.path.join(ROOT, "results", "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
