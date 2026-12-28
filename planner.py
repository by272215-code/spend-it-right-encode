"""Spend It Right planner: goal parsing, three agents, budget optimizer.

Every number shown to the manager comes from the trained model, the real
posts data, the manager's own budget, or a clearly labelled simulated price.
The goal parser is rule-based (keyword mapping) and labelled as such in the UI;
no LLM invents any figure.
"""
import json
import os
import pickle
import re
import string

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PRICE_PER_PREDICTED_VIEW = 0.25  # simulated, INR
RESERVE_FRACTION = 0.10
MAX_BUDGET_SHARE_PER_CREATOR = 0.35
MAX_POSTS_PER_CREATOR = 2

# Keyword -> (primary categories, adjacent categories, product label)
GOAL_RULES = [
    (r"sunscreen|skincare|skin care|beauty|makeup|lipstick|serum|shampoo|fashion|clothing|outfit|jewellery|jewelry",
     ["Howto & Style"], ["People & Blogs", "Entertainment"], "beauty / style product"),
    (r"phone|smartphone|laptop|gadget|app\b|software|tech|headphone|earbud|smartwatch|camera",
     ["Science & Technology"], ["Education", "Entertainment"], "tech product"),
    (r"food|snack|restaurant|drink|beverage|chocolate|recipe|kitchen",
     ["Howto & Style"], ["People & Blogs", "Entertainment"], "food product"),
    (r"fitness|gym|protein|workout|yoga|health|supplement|running|shoes|sneaker",
     ["Sports"], ["Howto & Style", "People & Blogs"], "fitness / health product"),
    (r"course|education|study|exam|college|students?|school|learning|coaching|book",
     ["Education"], ["People & Blogs", "Comedy", "Entertainment"], "education offer"),
    (r"song|music|album|concert|movie|film|trailer|web series|ott",
     ["Music", "Film & Animation"], ["Entertainment", "People & Blogs"], "entertainment launch"),
    (r"game|gaming|esports",
     ["Gaming"], ["Entertainment", "Science & Technology"], "gaming product"),
    (r"travel|hotel|trip|tour|flight|holiday",
     ["Travel & Events"], ["People & Blogs", "Entertainment"], "travel offer"),
    (r"car|bike|vehicle|scooter|ev\b",
     ["Autos & Vehicles"], ["Science & Technology", "Entertainment"], "vehicle"),
    (r"comedy|funny|meme|humour|humor",
     ["Comedy"], ["Entertainment", "People & Blogs"], "comedy-led campaign"),
]
AUDIENCE_RULES = [
    (r"college|students?|youth|young|gen ?z|teen", "college students / young audience"),
    (r"women|girls?|mothers?|moms?", "women"),
    (r"men|boys?|fathers?", "men"),
    (r"famil|parents|kids|children", "families"),
    (r"professional|office|working", "working professionals"),
]


def parse_goal(goal):
    text = (goal or "").lower()
    primary, adjacent, product = ["Entertainment"], ["People & Blogs", "Comedy"], "general campaign"
    for pattern, prim, adj, label in GOAL_RULES:
        if re.search(pattern, text):
            primary, adjacent, product = prim, adj, label
            break
    audience = "general audience"
    for pattern, label in AUDIENCE_RULES:
        if re.search(pattern, text):
            audience = label
            break
    budget = parse_budget(text)
    return {"primary_categories": primary, "adjacent_categories": adjacent,
            "product": product, "audience": audience, "budget_in_goal": budget}


def parse_budget(text):
    """Extract a budget like '10 lakh', '6,00,000', '1 crore', '500k'."""
    if not text:
        return None
    t = str(text).lower().replace("₹", " ").replace("rs.", " ").replace("rs", " ")
    m = re.search(r"([\d][\d,]*\.?\d*)\s*(crore|cr\b)", t)
    if m:
        return int(float(m.group(1).replace(",", "")) * 10_000_000)
    m = re.search(r"([\d][\d,]*\.?\d*)\s*(lakh|lac|l\b)", t)
    if m:
        return int(float(m.group(1).replace(",", "")) * 100_000)
    m = re.search(r"([\d][\d,]*\.?\d*)\s*k\b", t)
    if m:
        return int(float(m.group(1).replace(",", "")) * 1_000)
    m = re.search(r"\b([\d]{1,3}(?:,\d{2,3})+|\d{5,})\b", t)
    if m:
        return int(m.group(1).replace(",", ""))
    return None


class Planner:
    def __init__(self):
        with open(os.path.join(ROOT, "models", "models.pkl"), "rb") as f:
            bundle = pickle.load(f)
        self.models = bundle["models"]
        self.features = bundle["features"]
        self.cat_code = bundle["cat_code"]
        posts = pd.read_csv(os.path.join(ROOT, "data", "processed", "posts_anonymized.csv"),
                            parse_dates=["publish_time"])
        self.posts = posts
        self.trends = self._trend_scout(posts)
        self.creators = self._creator_pool(posts)
        with open(os.path.join(ROOT, "results", "metrics.json")) as f:
            self.metrics = json.load(f)

    # ---- Trend Scout: category momentum over time ----
    def _trend_scout(self, posts):
        posts = posts.copy()
        posts["week"] = posts["publish_time"].dt.tz_localize(None).dt.to_period("W").dt.start_time
        max_week = posts["week"].max()
        trends = {}
        for cat, grp in posts.groupby("category"):
            weekly = grp.groupby("week").agg(
                posts=("engagement", "size"),
                median_engagement=("engagement", "median")).reset_index()
            recent = weekly[weekly["week"] > max_week - pd.Timedelta(weeks=12)]
            earlier = weekly[(weekly["week"] <= max_week - pd.Timedelta(weeks=12)) &
                             (weekly["week"] > max_week - pd.Timedelta(weeks=24))]
            if len(recent) < 3 or len(earlier) < 3:
                trends[cat] = {"momentum": 0.0, "label": "not enough recent posts to call a trend",
                               "recent_posts": int(recent["posts"].sum())}
                continue
            # Slope of log weekly median engagement + volume change.
            x = np.arange(len(weekly))
            y = np.log1p(weekly["median_engagement"].to_numpy(dtype=float))
            slope = float(np.polyfit(x[-12:], y[-12:], 1)[0]) if len(weekly) >= 12 else 0.0
            vol_change = float(recent["posts"].mean() / max(1.0, earlier["posts"].mean()) - 1)
            momentum = float(np.clip(slope * 4 + vol_change * 0.3, -0.5, 0.5))
            if momentum > 0.08:
                label = "growing in recent weeks"
            elif momentum < -0.08:
                label = "cooling in recent weeks"
            else:
                label = " broadly steady".strip()
            trends[cat] = {"momentum": round(momentum, 3), "label": label,
                           "recent_posts": int(recent["posts"].sum()),
                           "weekly_slope_log_engagement": round(slope, 4)}
        return trends

    # ---- Campaign Auditor: trust checks, plain language, no accusations ----
    def _audit(self, grp, category_median_like_rate, category_median_comment_rate):
        flags, score = [], 100
        like_rate = float((grp["likes"] / grp["views"].clip(lower=1)).median())
        comment_rate = float((grp["comment_count"] / grp["views"].clip(lower=1)).median())
        dislike_ratio = float((grp["dislikes"] / (grp["likes"] + grp["dislikes"]).clip(lower=1)).median())
        eng = grp["engagement"].astype(float)
        cv = float(eng.std() / eng.mean()) if eng.mean() > 0 else 0.0
        comments_off = float(grp["comments_disabled"].mean())
        if category_median_like_rate and like_rate > 10 * category_median_like_rate:
            flags.append("Like rate is far above similar creators - worth verifying before paying.")
            score -= 25
        if category_median_comment_rate and comment_rate > 15 * category_median_comment_rate:
            flags.append("Comment rate is unusually high compared with similar creators - check comment quality.")
            score -= 20
        if dislike_ratio > 0.25:
            flags.append("A large share of ratings are dislikes - brand-safety check advised.")
            score -= 20
        if cv > 2.5:
            flags.append("Results swing a lot from post to post, so one post is a gamble.")
            score -= 15
        if comments_off > 0.5:
            flags.append("Comments are often switched off, so audience response is hard to judge.")
            score -= 15
        if len(grp) < 5:
            flags.append("Only a few past posts in the data, so estimates are less certain.")
            score -= 10
        return {"trust_score": max(20, score), "flags": flags,
                "like_rate": like_rate, "comment_rate": comment_rate,
                "dislike_ratio": dislike_ratio, "volatility_cv": cv}

    def _creator_pool(self, posts):
        cat_like = posts.assign(lr=posts["likes"] / posts["views"].clip(lower=1)) \
                        .groupby("category")["lr"].median().to_dict()
        cat_comment = posts.assign(cr=posts["comment_count"] / posts["views"].clip(lower=1)) \
                           .groupby("category")["cr"].median().to_dict()
        pool = []
        for creator_id, grp in posts.sort_values("publish_time").groupby("creator_id"):
            if len(grp) < 5:
                continue
            main_category = grp["category"].mode().iloc[0]
            audit = self._audit(grp, cat_like.get(main_category), cat_comment.get(main_category))
            pool.append({
                "creator_id": creator_id,
                "main_category": main_category,
                "categories": grp["category"].value_counts(normalize=True).round(3).to_dict(),
                "past_posts": int(len(grp)),
                "median_views": float(grp["views"].median()),
                "median_engagement": float(grp["engagement"].median()),
                "last_post": str(grp["publish_time"].max().date()),
                "history": grp,  # internal only, never serialised
                **audit,
            })
        return pool

    # ---- Influencer Intel: predict the creator's next post ----
    def _feature_row(self, creator, category):
        grp = creator["history"]
        log_views = np.log1p(grp["views"].clip(lower=0))
        log_eng = np.log1p(grp["engagement"])
        same_cat_share = float((grp["category"] == category).mean())
        cat_posts = self.posts[self.posts["category"] == category]
        row = {
            "category_code": self.cat_code.get(category, 0),
            "publish_hour": 18, "publish_dow": 5,  # planned slot: Saturday evening
            "title_len": float(grp["title_len"].median()),
            "title_words": float(max(3, grp["title_len"].median() / 6)),
            "title_caps_ratio": 0.1, "title_has_digit": 0,
            "title_has_exclaim": 0, "title_has_question": 0,
            "desc_len": 300, "tags_count": float(grp["tags_count"].median()),
            "comments_disabled": 0, "ratings_disabled": 0,
            "prior_posts": len(grp),
            "prior_median_log_views": float(log_views.median()),
            "prior_median_log_engagement": float(log_eng.median()),
            "prior_max_log_views": float(log_views.max()),
            "prior_like_rate": creator["like_rate"],
            "prior_comment_rate": creator["comment_rate"],
            "days_since_prev": 7,
            "cat_prior_median_log_engagement": float(np.log1p(cat_posts["engagement"]).median()),
            "cat_prior_posts": len(cat_posts),
            "prior_last_log_engagement": float(log_eng.iloc[-1]),
            "prior_last_log_views": float(log_views.iloc[-1]),
            "prior_std_log_engagement": float(log_eng.std()) if len(grp) > 1 else 0.5,
            "prior_mean_log_engagement": float(log_eng.mean()),
            "prior_same_category_share": same_cat_share,
        }
        return row

    def _predict_batch(self, rows):
        """Vectorised prediction for many creators at once (fast plan updates)."""
        X = pd.DataFrame(rows)[self.features]
        eng = np.expm1(self.models["engagement"].predict(X)).clip(min=0)
        lo = np.expm1(self.models["engagement_lo"].predict(X)).clip(min=0)
        hi = np.expm1(self.models["engagement_hi"].predict(X)).clip(min=0)
        views = np.expm1(self.models["views"].predict(X)).clip(min=0)
        return [{"predicted_engagement": float(eng[i]),
                 "engagement_low": float(min(lo[i], hi[i])),
                 "engagement_high": float(max(lo[i], hi[i])),
                 "predicted_views": float(views[i])} for i in range(len(rows))]

    def _candidates(self, parsed):
        wanted = parsed["primary_categories"] + parsed["adjacent_categories"]
        shortlist = []
        for creator in self.creators:
            fit = sum(creator["categories"].get(c, 0) for c in wanted)
            if fit < 0.3:
                continue
            category = creator["main_category"] if creator["main_category"] in wanted \
                else max(wanted, key=lambda c: creator["categories"].get(c, 0))
            shortlist.append((creator, category, fit))
        predictions = self._predict_batch(
            [self._feature_row(c, cat) for c, cat, _ in shortlist]) if shortlist else []
        out = []
        for (creator, category, fit), pred in zip(shortlist, predictions):
            price = int(round(np.clip(pred["predicted_views"] * PRICE_PER_PREDICTED_VIEW,
                                      5000, 400000) / 5000.0) * 5000)
            trend = self.trends.get(category, {"momentum": 0.0, "label": "steady"})
            trust_factor = 0.55 + 0.45 * (creator["trust_score"] / 100)
            trend_factor = 1 + trend["momentum"]
            fit_factor = 0.7 + 0.3 * fit
            primary_bonus = 3.5 if category in parsed["primary_categories"] else 1.0
            adjusted = (pred["predicted_engagement"] * trust_factor * trend_factor
                        * fit_factor * primary_bonus)
            out.append({
                "creator_id": creator["creator_id"], "category": category,
                "category_fit": round(float(fit), 2),
                "past_posts": creator["past_posts"],
                "median_views": int(creator["median_views"]),
                "median_engagement": int(creator["median_engagement"]),
                "trust_score": creator["trust_score"], "flags": creator["flags"],
                "trend_label": trend["label"], "trend_momentum": trend["momentum"],
                "simulated_price_per_post": price,
                "efficiency": adjusted / max(1, price),
                "adjusted_engagement": adjusted,
                **{k: int(round(v)) for k, v in pred.items()},
            })
        return sorted(out, key=lambda c: c["efficiency"], reverse=True)

    def plan(self, goal, budget=None, exclude_ids=None):
        parsed = parse_goal(goal)
        budget = int(budget or parsed["budget_in_goal"] or 1_000_000)
        budget = max(10_000, min(budget, 100_000_000))
        exclude = set(exclude_ids or [])
        candidates = [c for c in self._candidates(parsed) if c["creator_id"] not in exclude]
        spendable = budget * (1 - RESERVE_FRACTION)
        per_creator_cap = budget * MAX_BUDGET_SHARE_PER_CREATOR

        selected, spent = [], 0
        for cand in candidates:
            posts = 0
            while (posts < MAX_POSTS_PER_CREATOR
                   and spent + cand["simulated_price_per_post"] <= spendable
                   and (posts + 1) * cand["simulated_price_per_post"] <= per_creator_cap):
                posts += 1
                spent += cand["simulated_price_per_post"]
            if posts:
                selected.append({**cand, "posts": posts,
                                 "spend": posts * cand["simulated_price_per_post"]})
            if spent >= spendable * 0.98 or len(selected) >= 10:
                break

        letters = string.ascii_uppercase
        for i, s in enumerate(selected):
            s["label"] = f"Creator {letters[i]}"
            s["reason"] = self._reason(s, parsed)
            s["risk"] = s["flags"][0] if s["flags"] else \
                "No major trust flags; the main risk is normal post-to-post variation."
            s.pop("efficiency", None); s.pop("adjusted_engagement", None)
        selected_ids = {s["creator_id"] for s in selected}
        not_selected = []
        for cand in candidates:
            if cand["creator_id"] in selected_ids:
                continue
            not_selected.append({**cand, "label": f"Creator {cand['creator_id']}",
                                 "why_not": self._why_not(cand, selected, budget, spent)})
            if len(not_selected) >= 6:
                break
        for n in not_selected:
            n.pop("efficiency", None); n.pop("adjusted_engagement", None)

        disagreements = [
            {"creator": s["label"],
             "note": f"Trend Scout likes this category ({s['trend_label']}), but Campaign "
                     f"Auditor flagged: {s['flags'][0]} Allocation was reduced by the trust "
                     f"adjustment instead of dropping the creator outright."}
            for s in selected if s["trend_momentum"] > 0.08 and s["flags"]][:2]
        totals = {
            "budget": budget, "spend": int(spent),
            "reserve": int(budget - spent),
            "expected_engagement": int(sum(s["predicted_engagement"] * s["posts"] for s in selected)),
            "expected_engagement_low": int(sum(s["engagement_low"] * s["posts"] for s in selected)),
            "expected_engagement_high": int(sum(s["engagement_high"] * s["posts"] for s in selected)),
            "expected_views": int(sum(s["predicted_views"] * s["posts"] for s in selected)),
            "posts": int(sum(s["posts"] for s in selected)),
            "creators": len(selected),
        }
        tradeoffs = self._tradeoffs(selected, not_selected, parsed, budget)
        return {"parsed_goal": parsed, "totals": totals, "selected": selected,
                "not_selected": not_selected, "disagreements": disagreements,
                "tradeoffs": tradeoffs,
                "price_note": "Creator prices are simulated at Rs 0.25 per predicted view, "
                              "rounded and capped. They are not real rate cards.",
                "data_note": "Creators are anonymised. Predictions come from a model trained on "
                             "16,307 real India trending YouTube posts (2017-18, CC0). "
                             "Trending-only data makes estimates optimistic for a typical post."}

    def _reason(self, s, parsed):
        bits = [f"{s['category']} creator with {s['past_posts']} past posts in the data; "
                f"typical post reached about {s['median_views']:,} views."]
        if s["category_fit"] >= 0.7:
            bits.append("Most of their content already fits this campaign.")
        if s["trend_momentum"] > 0.08:
            bits.append(f"Trend Scout: this category is {s['trend_label']}.")
        elif s["trend_momentum"] < -0.08:
            bits.append(f"Trend Scout: this category is {s['trend_label']}, so the plan leans on the creator, not the trend.")
        bits.append(f"Influencer Intel predicts about {s['predicted_engagement']:,} engagements "
                    f"per post (80% range {s['engagement_low']:,}-{s['engagement_high']:,}).")
        bits.append(f"Campaign Auditor trust score {s['trust_score']}/100.")
        return " ".join(bits)

    def _why_not(self, cand, selected, budget, spent):
        if cand["flags"] and cand["trust_score"] < 70:
            return ("Held back by Campaign Auditor: " + cand["flags"][0] +
                    f" Trust score {cand['trust_score']}/100.")
        if cand["simulated_price_per_post"] > budget * MAX_BUDGET_SHARE_PER_CREATOR:
            return (f"One post would cost about Rs {cand['simulated_price_per_post']:,} (simulated), "
                    "more than the 35% single-creator cap for this budget.")
        if selected and cand["predicted_engagement"] / max(1, cand["simulated_price_per_post"]) < \
                min(s["predicted_engagement"] / max(1, s["simulated_price_per_post"]) for s in selected):
            return ("Lower predicted engagement per rupee than the creators already picked, "
                    "so the budget earns more elsewhere.")
        return "A reasonable backup, but the budget ran out after higher-ranked creators."

    def _tradeoffs(self, selected, not_selected, parsed, budget):
        out = [f"Kept about {RESERVE_FRACTION:.0%} of the budget in reserve for a second wave "
               "once early posts show real results.",
               "Capped any single creator at 35% of the budget and 2 posts, so one flop cannot sink the campaign."]
        if not_selected:
            top = not_selected[0]
            out.append(f"Given up: {top['label']} ({top['category']}, typical {top['median_views']:,} views). "
                       f"{top['why_not']}")
        if parsed["primary_categories"]:
            out.append("What could prove this plan wrong: the category trend cools, a picked "
                       "creator's next post underperforms their history, or real rate cards "
                       "differ from the simulated prices.")
        return out
