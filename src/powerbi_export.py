"""Step 6 - Export a star-schema data model for the Power BI dashboard.

Writes powerbi/data/*.csv (UTF-8, comma-separated, ISO dates):

  fact_ratings.csv     one row per rating, with train/test split flag
  dim_movies.csv       one row per movie
  dim_users.csv        one row per user
  bridge_movie_genre   movie <-> genre (many-to-many helper for genre slicers)
  dim_genre.csv        one row per genre
  movie_tags.csv       cleaned user tags
  model_metrics.csv    every evaluation metric in long format (experiment, system, metric, value)
  demo_recommendations.csv, parser_test.csv   prototype outputs
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
OUT = ROOT / "powerbi" / "data"


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from recommenders import temporal_split

    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(PROC / "ratings_clean.csv")
    m = pd.read_csv(PROC / "movies_clean.csv")
    t = pd.read_csv(PROC / "tags_clean.csv")

    # ---- fact table
    train, test = temporal_split(r)
    r = r.copy()
    r["split"] = np.where(r.index.isin(test.index), "test", "train")
    fact = r.assign(rating_date=pd.to_datetime(r.timestamp, unit="s").dt.date)[
        ["userId", "movieId", "rating", "liked", "rating_date", "rating_year", "split"]]
    fact.to_csv(OUT / "fact_ratings.csv", index=False)

    # ---- movies
    gcols = [c for c in m.columns if c.startswith("g_")]
    dim_m = m[["movieId", "title", "clean_title", "year", "decade", "genres", "n_genres",
               "n_ratings", "mean_rating", "imdbId", "tmdbId"]].copy()
    for c in ("year", "decade", "tmdbId"):
        dim_m[c] = dim_m[c].astype("Int64")
    dim_m["decade_label"] = dim_m["decade"].map(lambda d: f"{int(d)}s" if pd.notna(d) else "Unknown")
    dim_m["popularity_band"] = pd.cut(dim_m.n_ratings, [-1, 0, 1, 10, 50, 10_000],
                                      labels=["Never rated", "1 rating", "2-10", "11-50", "51+"]).astype(str)
    dim_m["popularity_order"] = dim_m.popularity_band.map(
        {"Never rated": 0, "1 rating": 1, "2-10": 2, "11-50": 3, "51+": 4})
    dim_m["imdb_url"] = "https://www.imdb.com/title/tt" + dim_m.imdbId.astype(str).str.zfill(7) + "/"
    dim_m.to_csv(OUT / "dim_movies.csv", index=False)

    # ---- genres (bridge for many-to-many)
    bridge = (m[["movieId", "genres"]].assign(genre=m.genres.str.split("|")).explode("genre")[["movieId", "genre"]])
    bridge.to_csv(OUT / "bridge_movie_genre.csv", index=False)
    pd.DataFrame({"genre": sorted(bridge.genre.unique())}).to_csv(OUT / "dim_genre.csv", index=False)

    # ---- users
    u = r.groupby("userId").agg(n_ratings=("rating", "size"), mean_rating=("rating", "mean"),
                                first_rating=("timestamp", "min"), last_rating=("timestamp", "max")).reset_index()
    u["mean_rating"] = u.mean_rating.round(3)
    u["first_rating"] = pd.to_datetime(u.first_rating, unit="s").dt.date
    u["last_rating"] = pd.to_datetime(u.last_rating, unit="s").dt.date
    u["activity_band"] = pd.cut(u.n_ratings, [0, 50, 100, 250, 10_000],
                                labels=["20-50", "51-100", "101-250", "251+"]).astype(str)
    u.to_csv(OUT / "dim_users.csv", index=False)

    # ---- tags
    t[["userId", "movieId", "tag"]].to_csv(OUT / "movie_tags.csv", index=False)

    # ---- metrics in long format
    rows = []
    off = pd.read_csv(RES / "offline_metrics.csv")
    for _, x in off.iterrows():
        for metric in ("nDCG@10", "Recall@10", "Precision@10", "Coverage"):
            rows.append(["Exp 1 - Offline top-10", x.model, metric, x[metric]])
    req = pd.read_csv(RES / "request_metrics.csv")
    for _, x in req.iterrows():
        for metric in ("nDCG@10", "Recall@10", "Constraint satisfaction@10"):
            rows.append(["Exp 2 - Simulated requests", x.system, metric, x[metric]])
    tune = pd.read_csv(RES / "validation_tuning.csv")
    for _, x in tune.iterrows():
        rows.append(["Validation tuning", f"{x.model} ({x.param})", "nDCG@10", x["nDCG@10"]])
    met = pd.DataFrame(rows, columns=["experiment", "system", "metric", "value"])
    order = {"Popularity (baseline)": 1, "Item-kNN CF": 2, "PureSVD CF": 3, "Popularity + request filter": 4,
             "Movie Wizard (PureSVD + request re-rank)": 5}
    met["system_order"] = met.system.map(order).fillna(9).astype(int)
    met.to_csv(OUT / "model_metrics.csv", index=False)

    pd.read_csv(RES / "demo_recommendations.csv").to_csv(OUT / "demo_recommendations.csv", index=False)
    pd.read_csv(RES / "parser_test.csv").to_csv(OUT / "parser_test.csv", index=False)
    for f in sorted(OUT.glob("*.csv")):
        print(f.name, len(pd.read_csv(f)))
    model_diagram()




def model_diagram():
    """Draw the Power BI star schema (figures/14_powerbi_data_model.png) from the exported files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    def rows(name):
        return len(pd.read_csv(OUT / f"{name}.csv"))

    boxes = {  # name: (x, y, color, subtitle)
        "fact_ratings": (0.5, 0.5, "#257de0", "fact"),
        "dim_movies": (0.5, 0.12, "#141b2d", "dimension"),
        "dim_users": (0.5, 0.88, "#141b2d", "dimension"),
        "bridge_movie_genre": (0.15, 0.12, "#00b894", "bridge"),
        "dim_genre": (0.15, 0.5, "#141b2d", "dimension"),
        "movie_tags": (0.85, 0.12, "#00b894", "tags"),
        "model_metrics": (0.85, 0.72, "#f47230", "results"),
        "parser_test /\ndemo_recommendations": (0.85, 0.92, "#f47230", "results"),
    }
    links = [("fact_ratings", "dim_movies", "movieId"), ("fact_ratings", "dim_users", "userId"),
             ("bridge_movie_genre", "dim_movies", "movieId\n(both)"), ("dim_genre", "bridge_movie_genre", "genre"),
             ("movie_tags", "dim_movies", "movieId")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for a, b, lab in links:
        (x1, y1), (x2, y2) = boxes[a][:2], boxes[b][:2]
        ax.plot([x1, x2], [y1, y2], color="#9aa3b2", lw=1.6, zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + (0.06 if y1 == y2 else 0.025), lab, ha="center", fontsize=8, color="#3a4560",
                bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=2)
    for name, (x, y, col, kind) in boxes.items():
        w, h = 0.22, 0.13
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                    facecolor=col, edgecolor="none", zorder=3))
        n = "" if "/" in name else f"{rows(name):,} rows  |  {kind}"
        ax.text(x, y + (0.018 if n else 0), name, ha="center", va="center", color="white", fontsize=9.5,
                fontweight="bold", zorder=4)
        if n:
            ax.text(x, y - 0.035, n, ha="center", va="center", color="white", fontsize=7.5, zorder=4)
    ax.set_title("Power BI data model (star schema exported by powerbi_export.py)", fontsize=11,
                 fontweight="bold", color="#191919")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "14_powerbi_data_model.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
