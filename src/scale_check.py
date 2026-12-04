"""Step 7 - Scalability check: repeat Experiment 1 on MovieLens 1M (10x more ratings).

MovieLens 1M may NOT be redistributed (GroupLens licence), so it is not in this repository.
Download it once from https://files.grouplens.org/datasets/movielens/ml-1m.zip and unzip it to
data/raw/ml-1m/ (ratings.dat, movies.dat). The script skips itself if the files are missing.

Writes results/scale_check.csv and figures/15_scale_check.png.
"""
import json
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recommenders import (Index, ItemKNNRecommender, PopularityRecommender,  # noqa: E402
                          PureSVDRecommender, evaluate, temporal_split)
import eda  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ML1M = ROOT / "data" / "raw" / "ml-1m"
RES, FIG = ROOT / "results", ROOT / "figures"


def load_1m():
    r = pd.read_csv(ML1M / "ratings.dat", sep="::", engine="python",
                    names=["userId", "movieId", "rating", "timestamp"])
    m = pd.read_csv(ML1M / "movies.dat", sep="::", engine="python", names=["movieId", "title", "genres"],
                    encoding="latin-1" if b"\xe9" in (ML1M / "movies.dat").read_bytes()[:50000] else "utf-8")
    return r, m


def run_dataset(name, ratings, movie_ids):
    t0 = time.perf_counter()
    train, test = temporal_split(ratings)
    tr2, va = temporal_split(train)
    idx_va = Index(tr2, movie_ids)
    best = {}
    for label, grid, make in (("Item-kNN CF", (20, 50, 100, 200), ItemKNNRecommender),
                              ("PureSVD CF", (10, 20, 50, 100), PureSVDRecommender)):
        scores = {g: evaluate(make(g).fit(tr2, idx_va), va)[0]["nDCG@10"] for g in grid}
        best[label] = max(scores, key=scores.get)
    idx = Index(train, movie_ids)
    rows, per_user = [], {}
    for mdl in (PopularityRecommender(), ItemKNNRecommender(best["Item-kNN CF"]),
                PureSVDRecommender(best["PureSVD CF"])):
        tracemalloc.start()
        t1 = time.perf_counter()
        mdl.fit(train, idx)
        fit_s = time.perf_counter() - t1
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        s, pu = evaluate(mdl, test)
        per_user[mdl.name] = pu.set_index("userId")["nDCG@10"]
        s["nDCG@10 p vs popularity"] = (float(wilcoxon(per_user[mdl.name], per_user["Popularity (baseline)"]).pvalue)
                                        if mdl.name != "Popularity (baseline)" else None)
        setting = {"Item-kNN CF": f"k={best['Item-kNN CF']}", "PureSVD CF": f"factors={best['PureSVD CF']}"}.get(mdl.name, "-")
        rows.append({"dataset": name, "model": mdl.name, "setting": setting, **s,
                     "fit_seconds": round(fit_s, 2), "fit_peak_memory_MB": round(peak, 1)})
    n_u, n_i = ratings.userId.nunique(), ratings.movieId.nunique()
    info = {"dataset": name, "ratings": len(ratings), "users": n_u, "movies": n_i,
            "sparsity": 1 - len(ratings) / (n_u * n_i),
            "sparse_matrix_MB": round(len(train) * (8 + 4) / 1e6 + (n_u + 1) * 4 / 1e6, 1),
            "dense_matrix_MB": round(n_u * len(movie_ids) * 8 / 1e6, 1),
            "total_seconds": round(time.perf_counter() - t0, 1)}
    return rows, info


def main():
    if not (ML1M / "ratings.dat").exists():
        print("MovieLens 1M not found in data/raw/ml-1m - scalability check skipped.")
        return
    small_r = pd.read_csv(ROOT / "data" / "processed" / "ratings_clean.csv")
    small_m = pd.read_csv(ROOT / "data" / "processed" / "movies_clean.csv")
    r1, m1 = load_1m()
    # same cleaning rules as data_prep.py
    r1 = r1.drop_duplicates(["userId", "movieId"], keep="last")
    r1 = r1[r1.rating.between(0.5, 5.0)]
    rows, infos = [], []
    for name, r, ids in (("ml-latest-small", small_r, small_m.movieId), ("ml-1m", r1, m1.movieId)):
        rr, info = run_dataset(name, r, ids)
        rows += rr
        infos.append(info)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "scale_check.csv", index=False)
    (RES / "scale_check_info.json").write_text(json.dumps(infos, indent=2, default=float))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    models = ["Popularity (baseline)", "Item-kNN CF", "PureSVD CF"]
    colors = ["#999999", eda.AQUA, eda.BLUE]
    x = np.arange(2)
    for ax, metric in zip(axes, ("nDCG@10", "Recall@10")):
        for i, (mname, col) in enumerate(zip(models, colors)):
            vals = [df[(df.dataset == d) & (df.model == mname)][metric].iloc[0] for d in ("ml-latest-small", "ml-1m")]
            ax.bar(x + (i - 1) * 0.26, vals, width=0.24, color=col, label=mname.replace(" (baseline)", ""))
            for xx, v in zip(x + (i - 1) * 0.26, vals):
                ax.text(xx, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5, color=eda.INK)
        ax.set_xticks(x)
        ax.set_xticklabels(["ml-latest-small\n(100K ratings)", "ml-1m\n(1M ratings)"])
        ax.set_title(metric)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Scalability check - same pipeline on a 10x larger dataset", fontsize=11, fontweight="bold", color=eda.INK)
    eda._save(fig, "15_scale_check.png")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(json.dumps(infos, indent=2, default=float))


if __name__ == "__main__":
    main()
