"""Step 4 - Movie Wizard prototype: free-text request -> constraints -> re-ranked CF list.

The proposal uses a large language model for the parsing step. This light prototype uses a
transparent, rule-based keyword parser instead (no API key, fully reproducible). The output
format (a constraint dictionary) is the same one an LLM would be asked to produce, so the
parser can later be swapped without changing the re-ranker.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
          "Sci-Fi", "Thriller", "War", "Western"]

# keyword -> genre (lower-case, matched on word boundaries)
GENRE_WORDS = {
    "action": "Action", "fight": "Action", "explosive": "Action",
    "adventure": "Adventure", "quest": "Adventure", "journey": "Adventure",
    "animation": "Animation", "animated": "Animation", "cartoon": "Animation", "anime": "Animation",
    "kids": "Children", "children": "Children", "family": "Children",
    "comedy": "Comedy", "funny": "Comedy", "laugh": "Comedy", "hilarious": "Comedy",
    "crime": "Crime", "heist": "Crime", "gangster": "Crime", "mafia": "Crime",
    "documentary": "Documentary", "true story": "Documentary",
    "drama": "Drama", "emotional": "Drama",
    "fantasy": "Fantasy", "magic": "Fantasy", "dragons": "Fantasy",
    "noir": "Film-Noir", "film noir": "Film-Noir",
    "horror": "Horror", "scary": "Horror", "creepy": "Horror", "terrifying": "Horror",
    "musical": "Musical", "singing": "Musical",
    "mystery": "Mystery", "detective": "Mystery", "whodunit": "Mystery",
    "romance": "Romance", "romantic": "Romance", "love story": "Romance", "date night": "Romance",
    "sci-fi": "Sci-Fi", "science fiction": "Sci-Fi", "space": "Sci-Fi", "robots": "Sci-Fi",
    "aliens": "Sci-Fi", "future": "Sci-Fi",
    "thriller": "Thriller", "suspense": "Thriller", "tense": "Thriller",
    "war": "War", "soldiers": "War",
    "western": "Western", "cowboy": "Western",
    # plurals
    "comedies": "Comedy", "cartoons": "Animation", "documentaries": "Documentary",
    "dramas": "Drama", "musicals": "Musical", "mysteries": "Mystery", "thrillers": "Thriller",
    "westerns": "Western", "horrors": "Horror", "romances": "Romance",
}

# mood words -> (genres to boost, user tags to boost)
MOODS = {
    "feel-good": (["Comedy", "Romance", "Children"], ["feel-good", "heartwarming", "funny"]),
    "cheer me up": (["Comedy", "Animation"], ["feel-good", "funny", "heartwarming"]),
    "sad": (["Drama"], ["sad", "tearjerker", "emotional"]),
    "cry": (["Drama", "Romance"], ["sad", "tearjerker", "emotional"]),
    "mind-bending": (["Sci-Fi", "Mystery", "Thriller"], ["mindfuck", "twist ending", "psychology", "surreal"]),
    "twist": (["Mystery", "Thriller"], ["twist ending", "plot twist"]),
    "dark": (["Crime", "Thriller", "Drama"], ["dark", "dark comedy", "atmospheric"]),
    "atmospheric": ([], ["atmospheric", "visually appealing"]),
    "thought-provoking": (["Drama"], ["thought-provoking", "philosophy", "psychology"]),
    "relaxing": (["Comedy", "Animation"], ["feel-good", "quirky"]),
    "light": (["Comedy"], ["funny", "feel-good"]),
    "quirky": (["Comedy"], ["quirky", "surreal"]),
    "superhero": (["Action"], ["superhero", "marvel", "comic book"]),
}

NEGATION = r"(?:no|not|without|avoid|nothing|except|don't want|dont want|but not)"
WORD_NUM = {"one": 1, "two": 2, "three": 3}


@dataclass
class Constraints:
    include_genres: list = field(default_factory=list)   # hard: movie must have >=1 of these
    exclude_genres: list = field(default_factory=list)   # hard: movie must have none
    boost_genres: list = field(default_factory=list)     # soft (from mood words)
    boost_tags: list = field(default_factory=list)       # soft (user tags)
    year_min: int | None = None
    year_max: int | None = None
    prefer_popular: bool = False
    prefer_hidden_gems: bool = False

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v not in (None, [], False)}


def _has(text, phrase):
    return re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text) is not None


def parse_request(text: str) -> Constraints:
    t = " " + text.lower().strip() + " "
    c = Constraints()

    # ---- genres, with negation ("no horror", "without romance")
    for word, genre in sorted(GENRE_WORDS.items(), key=lambda kv: -len(kv[0])):
        if not _has(t, word):
            continue
        negated = re.search(NEGATION + r"[\w\s,'-]{0,25}?(?<![a-z])" + re.escape(word) + r"(?![a-z])", t)
        target = c.exclude_genres if negated else c.include_genres
        if genre not in target:
            target.append(genre)
    c.include_genres = [g for g in c.include_genres if g not in c.exclude_genres]

    # ---- moods (soft)
    for mood, (genres, tags) in MOODS.items():
        if _has(t, mood):
            c.boost_genres += [g for g in genres if g not in c.boost_genres and g not in c.exclude_genres]
            c.boost_tags += [x for x in tags if x not in c.boost_tags]

    # ---- time period
    m = re.search(r"(?:from the |the )?(?:(19|20)?(\d)0)'?s", t)
    if m:
        century = m.group(1) or ("20" if m.group(2) in "012" else "19")
        start = int(century + m.group(2) + "0")
        c.year_min, c.year_max = start, start + 9
    m = re.search(r"(?:after|since|newer than|post)[ -](\d{4})", t)
    if m:
        c.year_min = int(m.group(1))
    m = re.search(r"(?:before|older than|pre)[ -](\d{4})", t)
    if m:
        c.year_max = int(m.group(1))
    if any(_has(t, w) for w in ("recent", "new", "modern", "latest")) and c.year_min is None:
        c.year_min = 2010
    if any(_has(t, w) for w in ("classic", "old", "old-school", "vintage")) and c.year_max is None:
        c.year_max = 1979

    # ---- popularity preference
    popular_words = ("popular", "well-known", "blockbuster", "mainstream", "famous")
    for w in popular_words:
        if _has(t, w):
            if re.search(NEGATION + r"[\w\s-]{0,10}?(?<![a-z])" + w, t):
                c.prefer_hidden_gems = True
            else:
                c.prefer_popular = True
    if any(_has(t, w) for w in ("hidden gem", "underrated", "lesser-known", "obscure")):
        c.prefer_hidden_gems = True
    return c


class MovieWizard:
    """Hybrid re-ranker: CF relevance (personal taste) + request match (constraints)."""

    def __init__(self, cf_model, movies, tags, alpha=0.5, pool=300):
        self.cf = cf_model
        self.alpha = alpha            # weight of personal taste vs request match
        self.pool = pool
        self.m = movies.set_index("movieId").reindex(cf_model.index.items)
        self.G = {g: self.m[f"g_{g}"].fillna(0).values.astype(bool) for g in GENRES}
        self.year = self.m["year"].values
        self.logpop = np.log1p(self.m["n_ratings"].fillna(0).values)
        tag_counts = tags.groupby(["movieId", "tag"]).size().rename("n").reset_index()
        self.tags = tag_counts.groupby("movieId").apply(lambda d: dict(zip(d.tag, d.n)),
                                                         include_groups=False)

    # hard constraints -> boolean mask over the catalogue
    def mask(self, c: Constraints, all_genres=False):
        """all_genres=True: a movie must have every requested genre ("romantic comedy" =
        Romance AND Comedy); False: at least one of them."""
        ok = np.ones(len(self.year), dtype=bool)
        if c.include_genres:
            combine = np.logical_and if all_genres else np.logical_or
            ok &= combine.reduce([self.G[g] for g in c.include_genres])
        for g in c.exclude_genres:
            ok &= ~self.G[g]
        if c.year_min is not None:
            ok &= np.nan_to_num(self.year, nan=-1) >= c.year_min
        if c.year_max is not None:
            ok &= np.nan_to_num(self.year, nan=1e9) <= c.year_max
        return ok

    def _soft_match(self, ids, c: Constraints):
        score = np.zeros(len(ids))
        j = np.searchsorted(self.cf.index.items, ids)
        if c.boost_genres:
            score += np.mean([self.G[g][j] for g in c.boost_genres], axis=0)
        if c.boost_tags:
            tag_hits = [sum(1 for x in c.boost_tags if x in self.tags.get(i, {})) for i in ids]
            score += np.minimum(np.array(tag_hits), 2) / 2
        if len(c.include_genres) > 1:          # reward movies that combine the asked genres
            score += np.mean([self.G[g][j] for g in c.include_genres], axis=0)
        if c.prefer_popular:
            score += self.logpop[j] / self.logpop.max()
        if c.prefer_hidden_gems:
            score += 1 - self.logpop[j] / self.logpop.max()
        n_parts = (bool(c.boost_genres) + bool(c.boost_tags) + (len(c.include_genres) > 1)
                   + c.prefer_popular + c.prefer_hidden_gems)
        return score / max(n_parts, 1)

    def recommend(self, uid, request: str | Constraints, n=10, explain=False):
        c = parse_request(request) if isinstance(request, str) else request
        # strict-then-relax: first require ALL asked genres, then ANY, then drop the period
        relaxed = False
        ids, s = self.cf.recommend(uid, n=self.pool, candidates_mask=self.mask(c, all_genres=True),
                                   return_scores=True)
        if len(ids) < n and len(c.include_genres) > 1:
            ids, s = self.cf.recommend(uid, n=self.pool, candidates_mask=self.mask(c), return_scores=True)
        if len(ids) < n:                       # not enough matches -> relax the year window
            relaxed = True
            c2 = Constraints(**{**c.__dict__, "year_min": None, "year_max": None})
            ids, s = self.cf.recommend(uid, n=self.pool, candidates_mask=self.mask(c2), return_scores=True)
        if len(ids) == 0:
            return pd.DataFrame()
        taste = (s - s.min()) / (s.max() - s.min() + 1e-9)
        match = self._soft_match(ids, c)
        has_soft = bool(c.boost_genres or c.boost_tags or len(c.include_genres) > 1
                        or c.prefer_popular or c.prefer_hidden_gems)
        final = self.alpha * taste + (1 - self.alpha) * match if has_soft else taste
        order = np.argsort(-final)[:n]
        out = self.m.loc[ids[order], ["title", "genres"]].copy()
        out["taste"] = taste[order].round(3)
        out["request_match"] = match[order].round(3)
        out["final_score"] = final[order].round(3)
        out = out.reset_index()
        if explain:
            return out, c, relaxed
        return out
