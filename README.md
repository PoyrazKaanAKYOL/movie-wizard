# Movie Wizard

**A hybrid film recommendation wizard sensitive to natural-language requests and personal taste**

YBS405 Big Data Management, term project. Piri Reis University, Management Information Systems.
Author: Poyraz Kaan Akyol

This repository is a light, fully reproducible prototype of the Movie Wizard idea. It cleans and explores a real movie-rating dataset, compares a popularity baseline with collaborative filtering (CF) on standard ranking metrics, and adds a small "wizard" that turns a free-text request such as *"a crime thriller from the 1970s, not too popular"* into constraints and re-ranks the CF list with them.

## Dataset

**MovieLens ml-latest-small** from GroupLens Research, University of Minnesota: <https://grouplens.org/datasets/movielens/latest/>

| File | Rows | Content |
|---|---|---|
| `ratings.csv` | 100,836 | userId, movieId, rating (0.5 to 5 stars), timestamp |
| `movies.csv` | 9,742 | movieId, title (with year), pipe-separated genres |
| `tags.csv` | 3,683 | free-text tags applied by users |
| `links.csv` | 9,742 | IMDb and TMDb ids |

610 users, March 1996 to September 2018. The raw files are in `data/raw/` together with the GroupLens README and licence. Row counts match the GroupLens documentation exactly (100,836 ratings, 3,683 tags, 9,742 movies, 610 users).

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM TiiS* 5(4): 19:1-19:19. https://doi.org/10.1145/2827872

## Repository structure

```
movie-wizard/
├── data/
│   ├── raw/                 original MovieLens files + licence
│   └── processed/           cleaned tables produced by src/data_prep.py
├── src/
│   ├── data_prep.py         cleaning and transformation
│   ├── eda.py               exploratory analysis and charts
│   ├── recommenders.py      popularity, Item-kNN and PureSVD models + metrics
│   ├── wizard.py            request parser and hybrid re-ranker
│   ├── evaluate.py          experiments, significance tests, demo
│   ├── powerbi_export.py    star-schema CSV export for the Power BI dashboard
│   ├── scale_check.py       Experiment 1 repeated on MovieLens 1M
│   └── run_all.py           runs the whole pipeline
├── notebooks/
│   └── Movie_Wizard_Analysis.ipynb   full analysis with outputs
├── powerbi/
│   ├── data/                9 CSV tables (fact, dimensions, results)
│   ├── PowerQuery.m         typed import scripts
│   ├── measures.dax         DAX measures
│   └── README.md            data model and relationships
├── figures/                 15 charts (PNG) + powerbi/ dashboard screenshots
├── results/                 metrics tables (CSV / JSON)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
cd src
python run_all.py          # about 30 seconds on a laptop
```

Or open `notebooks/Movie_Wizard_Analysis.ipynb` and run all cells.

## Method

1. **Cleaning and transformation.** Duplicate and range checks, timestamps converted to dates, release year extracted from the title, genres split into 20 one-hot columns, tags lower-cased and whitespace-normalised, the non-descriptive watch-list tag *"in netflix queue"* (131 rows) removed, per-movie popularity and mean rating added.
2. **EDA.** Rating distribution, long-tail popularity, user activity, genres, decades, activity over time, tags, and popularity against quality.
3. **Evaluation protocol.** Per-user temporal split: each user's latest 20% of ratings form the test set. A test movie counts as relevant if it was rated 4.0 or higher. Hyper-parameters are tuned on a validation split carved from the training data only.
4. **Models.** Popularity baseline (most-rated unseen movies), Item-kNN CF (cosine, k = 50), and PureSVD CF (20 factors).
5. **Movie Wizard.** A rule-based parser (keyword lexicon and regular expressions) extracts included and excluded genres, a time period, mood words, tags and a popularity preference. Hard constraints filter the catalogue (strict first, then relaxed), and soft preferences re-rank the PureSVD list: `final = 0.5 * taste + 0.5 * request_match`.

## Power BI dashboard

A four-page Power BI dashboard (Dataset Overview, Popularity & Long Tail, Model Results, Movie Wizard Demo) is built on the star schema in `powerbi/data/`. See `powerbi/README.md`.

Public view: the university Power BI tenant does not allow Publish to web, so the dashboard is shared as `powerbi/Movie_Wizard_Dashboard.pbix` (open it in Power BI Desktop). Screenshots of all four pages are in `figures/powerbi/`.

## Results

**Experiment 1: top-10 accuracy (591 test users)**

| Model | nDCG@10 | Recall@10 | Precision@10 | Catalogue coverage |
|---|---|---|---|---|
| Popularity (baseline) | 0.0742 | 0.0508 | 0.0563 | 1.0% |
| Item-kNN CF | 0.0795 | 0.0654 | 0.0624 | 5.0% |
| **PureSVD CF** | **0.0896** | **0.0733** | **0.0699** | **5.5%** |

PureSVD vs popularity: nDCG@10 +20.7% (Wilcoxon p = 0.007), Recall@10 +44.3% (p = 0.0003).

**Experiment 2: simulated free-text requests (591 synthetic requests, one per user)**

The requests are *synthetic*: each one is generated from a movie the user really liked in the test period, as "a &lt;genre&gt; movie from the &lt;decade&gt;s". No real users were involved.

| System | nDCG@10 | Recall@10 | Constraint satisfaction@10 |
|---|---|---|---|
| Popularity (baseline) | 0.028 | 0.041 | 10.8% |
| PureSVD CF | 0.042 | 0.067 | 12.9% |
| Popularity + request filter | 0.260 | 0.369 | 100% |
| **Movie Wizard** | **0.286** | **0.410** | **99.8%** |

Movie Wizard vs Popularity + filter: Wilcoxon p = 0.0003.

**Parser check.** All 20 development requests were parsed correctly. Of 8 unseen phrasings, written after the parser was frozen, 3 were parsed correctly (37.5%).

**Scalability check: MovieLens 1M (1,000,209 ratings, 6,040 users)**

The same Experiment 1 code was run on MovieLens 1M (`src/scale_check.py`). MovieLens 1M may not be redistributed, so it is not in this repository: download `ml-1m.zip` from <https://grouplens.org/datasets/movielens/1m/> and unzip it to `data/raw/ml-1m/`.

| Model | nDCG@10 | Recall@10 | p vs popularity (nDCG) |
|---|---|---|---|
| Popularity (baseline) | 0.0897 | 0.0468 | - |
| Item-kNN CF (k = 100) | 0.1126 | 0.0763 | < 0.001 |
| PureSVD CF (20 factors) | 0.1065 | 0.0767 | < 0.001 |

## Limitations

* ml-latest-small is a *development* dataset and small; MovieLens 1M was used only for the scalability check. The full project plans MovieLens 32M and Tag Genome.
* Runtime and plot overviews (TMDb) are not used, so time-of-viewing requests cannot be handled yet.
* The parser is rule-based and brittle on new phrasings. The full project replaces it with an LLM.
* No user study was run. All results are offline.

## Licence

Code: MIT. Data: MovieLens licence (see `data/raw/README.txt`), for research and non-commercial use with citation. This project is not endorsed by the University of Minnesota or GroupLens.
