"""Step 5 - Offline evaluation, request-aware evaluation and the wizard demo.

Writes:
  results/validation_tuning.csv      hyper-parameter search on a validation split
  results/offline_metrics.csv        Experiment 1: top-10 accuracy on the test split
  results/significance.json          paired Wilcoxon tests + bootstrap 95% CIs
  results/parser_test.csv            rule-based parser vs hand-labelled requests
  results/request_metrics.csv        Experiment 2: simulated free-text requests
  results/demo_recommendations.csv   example wizard outputs for one user
  figures/10_*.png ... figures/13_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recommenders import (Index, ItemKNNRecommender, PopularityRecommender,  # noqa: E402
                          PureSVDRecommender, evaluate, ndcg_at_k, recall_at_k, temporal_split)
from wizard import GENRES, Constraints, MovieWizard, parse_request  # noqa: E402
import eda  # noqa: E402  (re-uses the chart style)

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
SEED = 42
K = 10
COLORS = {"Popularity (baseline)": "#999999", "Item-kNN CF": eda.AQUA, "PureSVD CF": eda.BLUE,
          "Popularity + request filter": "#bbbbbb", "Movie Wizard (PureSVD + request re-rank)": eda.ORANGE}


def load():
    r = pd.read_csv(PROC / "ratings_clean.csv")
    m = pd.read_csv(PROC / "movies_clean.csv")
    t = pd.read_csv(PROC / "tags_clean.csv")
    return r, m, t


def bootstrap_ci(x, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------------ hyper-parameters
def tune(train, movies):
    tr, va = temporal_split(train)
    idx = Index(tr, movies.movieId)
    rows = []
    for k in (20, 50, 100, 200):
        s, _ = evaluate(ItemKNNRecommender(k).fit(tr, idx), va, K)
        rows.append({"model": "Item-kNN CF", "param": f"k={k}", **s})
    for f in (10, 20, 50, 100):
        s, _ = evaluate(PureSVDRecommender(f).fit(tr, idx), va, K)
        rows.append({"model": "PureSVD CF", "param": f"factors={f}", **s})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "validation_tuning.csv", index=False)
    best_k = int(df[df.model == "Item-kNN CF"].sort_values("nDCG@10").iloc[-1].param.split("=")[1])
    best_f = int(df[df.model == "PureSVD CF"].sort_values("nDCG@10").iloc[-1].param.split("=")[1])
    return best_k, best_f, df


# ------------------------------------------------------------------ experiment 1
def experiment_offline(train, test, movies, best_k, best_f):
    idx = Index(train, movies.movieId)
    models = [PopularityRecommender(), ItemKNNRecommender(best_k), PureSVDRecommender(best_f)]
    rows, per_user = [], {}
    for mdl in models:
        mdl.fit(train, idx)
        s, pu = evaluate(mdl, test, K)
        per_user[mdl.name] = pu.set_index("userId")
        lo, hi = bootstrap_ci(pu[f"nDCG@{K}"])
        rows.append({"model": mdl.name, **s, "nDCG@10 95% CI": f"[{lo:.4f}, {hi:.4f}]"})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "offline_metrics.csv", index=False)

    base = per_user["Popularity (baseline)"]
    sig = {}
    for name in ("Item-kNN CF", "PureSVD CF"):
        for metric in (f"nDCG@{K}", f"Recall@{K}"):
            a, b = per_user[name][metric], base[metric]
            stat, p = wilcoxon(a, b)
            sig[f"{name} vs Popularity, {metric}"] = {
                "mean_diff": float((a - b).mean()),
                "relative_improvement_pct": float(100 * (a.mean() - b.mean()) / b.mean()),
                "wilcoxon_p": float(p), "n_users": int(len(a))}
    return df, sig, {m.name: m for m in models}, idx


# ------------------------------------------------------------------ parser test
PARSER_CASES = [  # hand-written test requests with the constraints a human would extract
    ("A funny animated movie for family night, nothing scary", {"Animation", "Comedy", "Children"}, {"Horror"}, None, None),
    ("Something dark and mind-bending from the 90s", set(), set(), 1990, 1999),
    ("I want a romantic comedy but no musicals", {"Romance", "Comedy"}, {"Musical"}, None, None),
    ("A classic western", {"Western"}, set(), None, 1979),
    ("A recent sci-fi hidden gem with a twist", {"Sci-Fi"}, set(), 2010, None),
    ("feel-good movie made after 2005", set(), set(), 2005, None),
    ("a crime thriller from the 1970s, not too popular", {"Crime", "Thriller"}, set(), 1970, 1979),
    ("An underrated 80s horror", {"Horror"}, set(), 1980, 1989),
    ("A war drama", {"War", "Drama"}, set(), None, None),
    ("Space adventure with aliens", {"Sci-Fi", "Adventure"}, set(), None, None),
    ("A detective mystery, no romance please", {"Mystery"}, {"Romance"}, None, None),
    ("A documentary made before 2000", {"Documentary"}, set(), None, 2000),
    ("Something scary but not gory, from the 2000s", {"Horror"}, set(), 2000, 2009),
    ("A heist movie", {"Crime"}, set(), None, None),
    ("Kids movie with singing", {"Children", "Musical"}, set(), None, None),
    ("A film noir", {"Film-Noir"}, set(), None, None),
    ("Action but without war", {"Action"}, {"War"}, None, None),
    ("A love story that will make me cry", {"Romance"}, set(), None, None),
    ("An old fantasy movie with dragons", {"Fantasy"}, set(), None, 1979),
    ("A modern superhero movie", set(), set(), 2010, None),
]

# Written AFTER the parser was frozen and never used to change it: an honest check of how the
# rule-based parser handles phrasings it was not designed for.
PARSER_UNSEEN_CASES = [
    ("Anything except comedies", set(), {"Comedy"}, None, None),
    ("A movie like Inception", {"Sci-Fi", "Thriller"}, set(), None, None),
    ("A spooky film from 2012", {"Horror"}, set(), 2012, 2012),
    ("Give me a gripping courtroom drama", {"Drama"}, set(), None, None),
    ("Something with zombies, made in the last decade", {"Horror"}, set(), 2009, None),
    ("A sixties spy movie", {"Action", "Thriller"}, set(), 1960, 1969),
    ("Not in the mood for anything violent, maybe a cartoon", {"Animation"}, set(), None, None),
    ("A Pixar-style movie for kids", {"Animation", "Children"}, set(), None, None),
]


def parser_test():
    rows = []
    cases = [(*c, "development") for c in PARSER_CASES] + [(*c, "unseen") for c in PARSER_UNSEEN_CASES]
    for text, inc, exc, ymin, ymax, split in cases:
        c = parse_request(text)
        ok = {"genres_in": set(c.include_genres) == inc, "genres_out": set(c.exclude_genres) == exc,
              "period": (c.year_min, c.year_max) == (ymin, ymax)}
        rows.append({"set": split, "request": text, **{k: int(v) for k, v in ok.items()},
                     "all_correct": int(all(ok.values())), "parsed": json.dumps(c.as_dict())})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "parser_test.csv", index=False)
    return df


# ------------------------------------------------------------------ experiment 2
def experiment_requests(models, train, test, movies, tags, n_users=None):
    """SIMULATED requests: for each test user one request is generated from a movie the
    user actually liked in the held-out period ("a <genre> movie from the <decade>s").
    Ground truth = the user's held-out liked movies that satisfy that request."""
    rng = np.random.default_rng(SEED)
    mv = movies.set_index("movieId")
    liked = test[test.rating >= 4.0].groupby("userId").movieId.apply(list)
    svd, pop = models["PureSVD CF"], models["Popularity (baseline)"]
    wiz = MovieWizard(svd, movies, tags)
    rows, examples = [], []
    for uid, items in liked.items():
        if uid not in svd.index.u2i:
            continue
        items = [i for i in items if not np.isnan(mv.at[i, "year"]) and mv.at[i, "genres"] != "Unknown"]
        if not items:
            continue
        seed_item = items[rng.integers(len(items))]
        gs = [g for g in mv.at[seed_item, "genres"].split("|") if g in GENRES]
        if not gs:
            continue
        g = gs[rng.integers(len(gs))]
        dec = int(mv.at[seed_item, "year"] // 10 * 10)
        text = f"a {g.lower()} movie from the {dec}s"
        c = parse_request(text)
        truth = {i for i in items if g in mv.at[i, "genres"].split("|") and dec <= mv.at[i, "year"] <= dec + 9}
        mask = wiz.mask(c)
        recs = {
            "Popularity (baseline)": pop.recommend(uid, K),
            "PureSVD CF": svd.recommend(uid, K),
            "Popularity + request filter": pop.recommend(uid, K, candidates_mask=mask),
            "Movie Wizard (PureSVD + request re-rank)": wiz.recommend(uid, c, n=K).movieId.values,
        }
        row = {"userId": uid, "request": text,
               "parsed_ok": int(c.include_genres == [g] and c.year_min == dec and c.year_max == dec + 9)}
        for name, rec in recs.items():
            sat = np.mean([(g in mv.at[i, "genres"].split("|")) and (dec <= (mv.at[i, "year"] if not np.isnan(mv.at[i, "year"]) else -1) <= dec + 9)
                           for i in rec]) if len(rec) else 0.0
            row[f"{name}|nDCG@10"] = ndcg_at_k(rec, truth, K)
            row[f"{name}|Recall@10"] = recall_at_k(rec, truth, K)
            row[f"{name}|Constraint satisfaction@10"] = sat
        rows.append(row)
    pu = pd.DataFrame(rows)
    pu.to_csv(RES / "request_per_user.csv", index=False)
    summ = []
    for name in recs:
        summ.append({"system": name,
                     "nDCG@10": pu[f"{name}|nDCG@10"].mean(),
                     "Recall@10": pu[f"{name}|Recall@10"].mean(),
                     "Constraint satisfaction@10": pu[f"{name}|Constraint satisfaction@10"].mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "request_metrics.csv", index=False)
    a, b = pu["Movie Wizard (PureSVD + request re-rank)|nDCG@10"], pu["Popularity + request filter|nDCG@10"]
    sig = {"Wizard vs Popularity+filter nDCG@10 wilcoxon_p": float(wilcoxon(a, b).pvalue),
           "Wizard vs PureSVD nDCG@10 wilcoxon_p": float(wilcoxon(a, pu["PureSVD CF|nDCG@10"]).pvalue),
           "n_requests": int(len(pu)), "parser_accuracy_on_generated": float(pu.parsed_ok.mean())}
    return summ, sig, wiz


# ------------------------------------------------------------------ demo
DEMO_REQUESTS = [
    "Something dark and mind-bending from the 90s",
    "A funny animated movie for family night, nothing scary",
    "A crime thriller from the 1970s, not too popular",
    "A romantic comedy but no musicals",
]


def demo(wiz, svd, movies, train, uid=None):
    if uid is None:     # a typical user: median activity
        cnt = train.userId.value_counts()
        uid = int(cnt.index[np.argsort(np.abs(cnt.values - cnt.median()))[0]])
    mv = movies.set_index("movieId")
    hist = train[(train.userId == uid) & (train.rating >= 4.5)].sort_values("rating", ascending=False)
    profile = mv.loc[hist.movieId.head(8), "title"].tolist()
    out = []
    plain = svd.recommend(uid, 5)
    for rank, i in enumerate(plain, 1):
        out.append({"request": "(no request - plain CF)", "rank": rank, "title": mv.at[i, "title"],
                    "genres": mv.at[i, "genres"], "taste": None, "request_match": None, "final_score": None})
    for q in DEMO_REQUESTS:
        recs, c, relaxed = wiz.recommend(uid, q, n=5, explain=True)
        for rank, r in enumerate(recs.itertuples(), 1):
            out.append({"request": q, "rank": rank, "title": r.title, "genres": r.genres,
                        "taste": r.taste, "request_match": r.request_match, "final_score": r.final_score,
                        "constraints": json.dumps(c.as_dict())})
    df = pd.DataFrame(out)
    df.to_csv(RES / "demo_recommendations.csv", index=False)
    return uid, profile, df


# ------------------------------------------------------------------ charts
def charts(off, req, tune_df, parser_df):
    # 10. offline comparison
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric in zip(axes, ("nDCG@10", "Recall@10")):
        vals = off[metric].values
        ax.bar(off.model, vals, color=[COLORS[m] for m in off.model], width=0.6)
        for x, v in zip(off.model, vals):
            ax.text(x, v + vals.max() * 0.02, f"{v:.3f}", ha="center", fontsize=9, color=eda.INK)
        ax.set_title(metric)
        ax.set_ylim(0, vals.max() * 1.2)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(range(len(off)))
        ax.set_xticklabels([m.replace(" (baseline)", "\n(baseline)").replace(" CF", "\nCF") for m in off.model], fontsize=9)
    fig.suptitle(f"Experiment 1 - Top-10 accuracy on the held-out test period ({int(off['Users evaluated'].iloc[0])} users)",
                 fontsize=11, fontweight="bold", color=eda.INK)
    eda._save(fig, "10_offline_metrics.png")

    # 11. request-aware comparison
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    short = {"Popularity (baseline)": "Popularity", "PureSVD CF": "PureSVD CF",
             "Popularity + request filter": "Popularity\n+ filter",
             "Movie Wizard (PureSVD + request re-rank)": "Movie\nWizard"}
    for ax, metric in zip(axes, ("nDCG@10", "Recall@10", "Constraint satisfaction@10")):
        vals = req[metric].values
        ax.bar([short[s] for s in req.system], vals, color=[COLORS[s] for s in req.system], width=0.6)
        for x, v in zip([short[s] for s in req.system], vals):
            ax.text(x, v + vals.max() * 0.02, f"{v:.3f}", ha="center", fontsize=9, color=eda.INK)
        ax.set_title(metric, fontsize=11)
        ax.set_ylim(0, vals.max() * 1.2)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle("Experiment 2 - Simulated free-text requests (one per test user)",
                 fontsize=11, fontweight="bold", color=eda.INK)
    eda._save(fig, "11_request_metrics.png")

    # 12. tuning curves
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, model, color in zip(axes, ("Item-kNN CF", "PureSVD CF"), (eda.AQUA, eda.BLUE)):
        d = tune_df[tune_df.model == model]
        ax.plot(d.param.str.split("=").str[1], d["nDCG@10"], marker="o", color=color, lw=2, ms=6)
        ax.set(title=f"{model}: validation nDCG@10", xlabel=d.param.iloc[0].split("=")[0], ylabel="nDCG@10")
    eda._save(fig, "12_tuning.png")

    # 13. parser accuracy
    cols = ["genres_in", "genres_out", "period", "all_correct"]
    labels = ["Included genres", "Excluded genres", "Time period", "Whole request"]
    dev = parser_df[parser_df.set == "development"][cols].mean().values * 100
    uns = parser_df[parser_df.set == "unseen"][cols].mean().values * 100
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    n_dev, n_uns = (parser_df.set == "development").sum(), (parser_df.set == "unseen").sum()
    ax.barh(y + 0.19, dev, height=0.36, color=eda.BLUE, label=f"Development requests (n={n_dev})")
    ax.barh(y - 0.19, uns, height=0.36, color=eda.ORANGE, label=f"Unseen requests (n={n_uns})")
    for yy, v in zip(y + 0.19, dev):
        ax.text(v + 1, yy, f"{v:.0f}%", va="center", fontsize=8, color=eda.INK)
    for yy, v in zip(y - 0.19, uns):
        ax.text(v + 1, yy, f"{v:.0f}%", va="center", fontsize=8, color=eda.INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 115)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8, frameon=False)
    ax.set(title="Rule-based request parser: share of requests parsed correctly", xlabel="% correct")
    ax.grid(axis="y", visible=False)
    eda._save(fig, "13_parser_accuracy.png")


def main():
    RES.mkdir(exist_ok=True)
    r, m, t = load()
    train, test = temporal_split(r)
    best_k, best_f, tune_df = tune(train, m)
    off, sig, models, idx = experiment_offline(train, test, m, best_k, best_f)
    parser_df = parser_test()
    req, sig2, wiz = experiment_requests(models, train, test, m, t)
    uid, profile, demo_df = demo(wiz, models["PureSVD CF"], m, train)
    charts(off, req, tune_df, parser_df)
    summary = {
        "split": {"train_ratings": int(len(train)), "test_ratings": int(len(test)),
                  "test_liked_ratings": int((test.rating >= 4).sum())},
        "chosen_hyperparameters": {"item_knn_k": best_k, "puresvd_factors": best_f},
        "significance_experiment1": sig,
        "experiment2": sig2,
        "parser_accuracy_development": float(parser_df[parser_df.set == "development"].all_correct.mean()),
        "parser_accuracy_unseen": float(parser_df[parser_df.set == "unseen"].all_correct.mean()),
        "demo_user": uid, "demo_user_top_rated": profile,
    }
    (RES / "significance.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 200)
    print(off.round(4).to_string(index=False))
    print(req.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(parser_df[parser_df.set == "unseen"][["request", "all_correct", "parsed"]].to_string(index=False))
    print(demo_df[["request", "rank", "title", "genres", "final_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
