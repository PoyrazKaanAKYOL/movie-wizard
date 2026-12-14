# Power BI dashboard

The `data/` folder is a star-schema export of the cleaned MovieLens data and every evaluation result. It is created by `src/powerbi_export.py`, which `run_all.py` also runs.

| Table | Grain | Key |
|---|---|---|
| `fact_ratings` | one rating (100,836) | userId, movieId |
| `dim_movies` | one movie (9,742) | movieId |
| `dim_users` | one user (610) | userId |
| `bridge_movie_genre` | movie x genre (22,084) | movieId, genre |
| `dim_genre` | one genre (20) | genre |
| `movie_tags` | one tag application (3,552) | movieId |
| `model_metrics` | experiment x system x metric | - |
| `demo_recommendations`, `parser_test` | prototype outputs | - |

* `PowerQuery.m`: import scripts with fixed data types. The `en-US` culture makes decimals parse correctly on any regional setting.
* `measures.dax`: all DAX measures used in the report.
* `Movie_Wizard_Dashboard.pbix`: the four-page dashboard file (open in Power BI Desktop). Screenshots are in `figures/powerbi/`.

**Relationships:** `fact_ratings[movieId]` → `dim_movies[movieId]`, `fact_ratings[userId]` → `dim_users[userId]`, `bridge_movie_genre[movieId]` → `dim_movies[movieId]` (cross-filter: both), `bridge_movie_genre[genre]` → `dim_genre[genre]`, `movie_tags[movieId]` → `dim_movies[movieId]`.
