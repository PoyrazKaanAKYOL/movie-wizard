"""Step 2 - Exploratory data analysis and visualisation.

Reads data/processed/*.csv, writes PNG charts to figures/ and summary numbers
to results/eda_summary.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
RES = ROOT / "results"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.family": "DejaVu Sans",
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load():
    r = pd.read_csv(PROC / "ratings_clean.csv", parse_dates=["datetime"])
    m = pd.read_csv(PROC / "movies_clean.csv")
    t = pd.read_csv(PROC / "tags_clean.csv")
    return r, m, t


def run():
    r, m, t = load()
    s = {}

    # 1. rating distribution
    dist = r.rating.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(dist.index.astype(str), dist.values, color=BLUE, width=0.7)
    for x, v in zip(dist.index.astype(str), dist.values):
        if v == dist.max():
            ax.annotate(f"{v:,}", (x, v), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set(title="Distribution of ratings (0.5-5 stars)", xlabel="Rating", ylabel="Number of ratings")
    ax.grid(axis="x", visible=False)
    _save(fig, "01_rating_distribution.png")
    s["rating_mean"] = round(float(r.rating.mean()), 3)
    s["rating_median"] = float(r.rating.median())
    s["share_ratings_ge4"] = round(float((r.rating >= 4).mean()), 3)
    s["most_common_rating"] = float(dist.idxmax())
    s["share_half_star"] = round(float((r.rating % 1 != 0).mean()), 3)

    # 2. long tail of item popularity
    pop = r.movieId.value_counts().values
    cum = np.cumsum(pop) / pop.sum()
    top_share = float(cum[int(len(pop) * 0.10) - 1])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(1, len(pop) + 1), pop, color=BLUE, lw=2)
    ax.set_yscale("log")
    ax.axvline(int(len(pop) * 0.10), color=ORANGE, lw=1.5, ls="--")
    ax.text(int(len(pop) * 0.10) + 120, pop.max() * 0.6,
            f"Top 10% of movies = {top_share:.0%} of all ratings", color=INK, fontsize=9)
    ax.set(title="Long tail: ratings per movie (sorted)", xlabel="Movie rank by popularity",
           ylabel="Ratings (log scale)")
    _save(fig, "02_long_tail_movies.png")
    s["movies_with_1_rating"] = int((pop == 1).sum())
    s["share_ratings_top10pct_movies"] = round(top_share, 3)
    s["median_ratings_per_movie"] = float(np.median(pop))

    # 3. ratings per user
    upu = r.userId.value_counts()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(upu.values, bins=np.logspace(np.log10(20), np.log10(upu.max()), 30),
            color=BLUE, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ax.axvline(upu.median(), color=ORANGE, lw=1.5, ls="--")
    ax.text(upu.median() * 1.08, ax.get_ylim()[1] * 0.85, f"Median = {upu.median():.0f}", color=INK, fontsize=9)
    ax.set(title="Ratings per user", xlabel="Ratings per user (log scale)", ylabel="Users")
    _save(fig, "03_ratings_per_user.png")
    s["ratings_per_user_min"] = int(upu.min())
    s["ratings_per_user_median"] = float(upu.median())
    s["ratings_per_user_max"] = int(upu.max())

    # 4. genres: count of movies and average rating
    gcols = [c for c in m.columns if c.startswith("g_") and c not in ("g_Unknown", "g_IMAX")]
    g = pd.DataFrame({
        "genre": [c[2:] for c in gcols],
        "movies": [int(m[c].sum()) for c in gcols],
    })
    rm = r.merge(m[["movieId"] + gcols], on="movieId")
    g["ratings"] = [int(rm[c].sum()) for c in gcols]
    g["avg_rating"] = [round(float(rm.loc[rm[c] == 1, "rating"].mean()), 3) for c in gcols]
    g = g.sort_values("movies")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(g.genre, g.movies, color=BLUE, height=0.7)
    for y, v in zip(g.genre, g.movies):
        ax.text(v + 40, y, f"{v:,}", va="center", fontsize=8, color=MUTED)
    ax.set(title="Number of movies per genre (multi-label)", xlabel="Movies")
    ax.grid(axis="y", visible=False)
    _save(fig, "04_movies_per_genre.png")

    g2 = g.sort_values("avg_rating")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(g2.genre, g2.avg_rating, color=AQUA, height=0.7)
    ax.axvline(s["rating_mean"], color=ORANGE, lw=1.5, ls="--")
    ax.text(s["rating_mean"] + 0.01, -0.9, f"overall mean {s['rating_mean']:.2f}", fontsize=8, color=INK)
    for y, v in zip(g2.genre, g2.avg_rating):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(3.0, 4.1)
    ax.set(title="Average rating by genre", xlabel="Mean rating")
    ax.grid(axis="y", visible=False)
    _save(fig, "05_avg_rating_by_genre.png")
    s["genre_table"] = g.sort_values("movies", ascending=False).to_dict(orient="records")

    # 5. release decade
    dec = m.dropna(subset=["decade"]).groupby("decade").movieId.count()
    dec = dec[dec.index >= 1910]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(dec.index.astype(int).astype(str) + "s", dec.values, color=BLUE, width=0.7)
    ax.set(title="Movies by release decade", xlabel="Decade", ylabel="Movies")
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), rotation=45)
    _save(fig, "06_movies_by_decade.png")
    s["movies_by_decade"] = {str(int(k)): int(v) for k, v in dec.items()}

    # 6. rating activity over time
    yr = r.groupby("rating_year").agg(n=("rating", "size"), mean=("rating", "mean"))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(yr.index, yr.n, color=BLUE, lw=2, marker="o", ms=4)
    ax.set(title="Ratings submitted per year", xlabel="Year", ylabel="Ratings")
    _save(fig, "07_ratings_per_year.png")
    s["busiest_rating_year"] = int(yr.n.idxmax())

    # 7. top tags
    tt = t.tag.value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(tt.index, tt.values, color=AQUA, height=0.7)
    ax.set(title="Most frequent user tags (after normalisation)", xlabel="Tag applications")
    ax.grid(axis="y", visible=False)
    _save(fig, "08_top_tags.png")
    s["top_tags"] = tt.sort_values(ascending=False).to_dict()
    s["movies_with_tags"] = int(t.movieId.nunique())

    # 8. popularity vs quality
    mm = m[m.n_ratings >= 1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(mm.n_ratings, mm.mean_rating, s=10, color=BLUE, alpha=0.35, edgecolors="none")
    ax.set_xscale("log")
    ax.set(title="Popularity vs average rating per movie", xlabel="Number of ratings (log)",
           ylabel="Mean rating")
    _save(fig, "09_popularity_vs_rating.png")
    s["corr_log_pop_mean_rating"] = round(float(np.corrcoef(np.log(mm.n_ratings), mm.mean_rating)[0, 1]), 3)

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "eda_summary.json").write_text(json.dumps(s, indent=2, default=float))
    return s


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=float))
