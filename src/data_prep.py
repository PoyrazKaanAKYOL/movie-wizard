"""Step 1 - Data loading, cleaning and transformation.

Input : data/raw/{ratings,movies,tags,links}.csv  (MovieLens ml-latest-small, GroupLens)
Output: data/processed/{ratings_clean,movies_clean,tags_clean}.csv
        results/cleaning_log.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

NON_DESCRIPTIVE_TAGS = {"in netflix queue"}
YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def load_raw():
    ratings = pd.read_csv(RAW / "ratings.csv")
    movies = pd.read_csv(RAW / "movies.csv")
    tags = pd.read_csv(RAW / "tags.csv")
    links = pd.read_csv(RAW / "links.csv")
    return ratings, movies, tags, links


def clean(ratings, movies, tags, links):
    log = {"raw": {
        "ratings_rows": int(len(ratings)), "movies_rows": int(len(movies)),
        "tags_rows": int(len(tags)), "links_rows": int(len(links)),
        "users": int(ratings.userId.nunique()),
        "rated_movies": int(ratings.movieId.nunique()),
    }}

    # --- missing values -------------------------------------------------
    log["missing_values"] = {
        "ratings": {k: int(v) for k, v in ratings.isna().sum().items()},
        "movies": {k: int(v) for k, v in movies.isna().sum().items()},
        "tags": {k: int(v) for k, v in tags.isna().sum().items()},
        "links": {k: int(v) for k, v in links.isna().sum().items()},
    }

    # --- ratings: duplicates, valid range, timestamp ---------------------
    n0 = len(ratings)
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"], keep="last")
    log["ratings_duplicate_user_movie_removed"] = int(n0 - len(ratings))
    valid = ratings.rating.between(0.5, 5.0)
    log["ratings_out_of_range_removed"] = int((~valid).sum())
    ratings = ratings[valid].copy()
    ratings["datetime"] = pd.to_datetime(ratings.timestamp, unit="s")
    ratings["rating_year"] = ratings.datetime.dt.year
    ratings["liked"] = (ratings.rating >= 4.0).astype(int)

    # --- movies: release year, genres -----------------------------------
    movies = movies.copy()
    movies["title"] = movies.title.str.strip()
    movies["year"] = movies.title.str.extract(YEAR_RE)[0].astype("float")
    log["movies_without_year"] = int(movies.year.isna().sum())
    movies["clean_title"] = movies.title.str.replace(YEAR_RE, "", regex=True).str.strip()
    movies["genres"] = movies.genres.replace("(no genres listed)", "Unknown")
    log["movies_no_genre_label"] = int((movies.genres == "Unknown").sum())
    movies["genre_list"] = movies.genres.str.split("|")
    movies["n_genres"] = movies.genre_list.str.len()
    movies["decade"] = (movies.year // 10 * 10).astype("Int64")

    n0 = len(movies)
    movies = movies.drop_duplicates(subset=["movieId"])
    log["movies_duplicate_id_removed"] = int(n0 - len(movies))
    dup_titles = movies.duplicated(subset=["title"], keep=False)
    log["movies_duplicate_titles_flagged"] = int(dup_titles.sum())

    # movies that were never rated cannot be learned by CF -> keep, but flag
    rated = set(ratings.movieId)
    movies["n_ratings"] = movies.movieId.map(ratings.movieId.value_counts()).fillna(0).astype(int)
    movies["mean_rating"] = movies.movieId.map(ratings.groupby("movieId").rating.mean()).round(3)
    log["movies_never_rated"] = int((~movies.movieId.isin(rated)).sum())

    # links: tmdb id present?
    movies = movies.merge(links[["movieId", "imdbId", "tmdbId"]], on="movieId", how="left")

    # --- tags: normalise text -------------------------------------------
    tags = tags.copy()
    log["tags_unique_raw"] = int(tags.tag.nunique())
    n0 = len(tags)
    tags = tags.dropna(subset=["tag"])
    tags["tag"] = tags.tag.astype(str).str.lower().str.strip()
    tags["tag"] = tags.tag.str.replace(r"\s+", " ", regex=True)
    tags = tags[tags.tag != ""]
    tags = tags.drop_duplicates(subset=["userId", "movieId", "tag"])
    log["tags_removed_empty_or_duplicate"] = int(n0 - len(tags))
    # "in netflix queue" is a personal watch-list marker, not a description of the film
    n1 = len(tags)
    tags = tags[~tags.tag.isin(NON_DESCRIPTIVE_TAGS)]
    log["tags_removed_non_descriptive"] = int(n1 - len(tags))
    log["tags_unique_after_normalisation"] = int(tags.tag.nunique())

    # one-hot genre matrix (transformation used by EDA and the wizard)
    genre_dummies = movies.genres.str.get_dummies(sep="|")
    log["genres"] = sorted(genre_dummies.columns.tolist())

    log["clean"] = {
        "ratings_rows": int(len(ratings)), "movies_rows": int(len(movies)),
        "tags_rows": int(len(tags)), "users": int(ratings.userId.nunique()),
        "rated_movies": int(ratings.movieId.nunique()),
        "sparsity": float(1 - len(ratings) / (ratings.userId.nunique() * ratings.movieId.nunique())),
        "date_min": str(ratings.datetime.min().date()), "date_max": str(ratings.datetime.max().date()),
    }
    return ratings, movies, tags, genre_dummies, log


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    ratings, movies, tags, genre_dummies, log = clean(*load_raw())
    ratings.to_csv(PROC / "ratings_clean.csv", index=False)
    m = movies.drop(columns=["genre_list"]).join(genre_dummies.add_prefix("g_"))
    m.to_csv(PROC / "movies_clean.csv", index=False)
    tags.to_csv(PROC / "tags_clean.csv", index=False)
    (RES / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
