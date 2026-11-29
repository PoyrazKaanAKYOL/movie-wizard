"""Step 3 - Recommendation models and ranking metrics.

* PopularityRecommender  - baseline: recommends the most-rated movies the user has not seen
                           (the "what everybody watches" logic of popular platforms).
* ItemKNNRecommender     - item-based collaborative filtering, cosine similarity on the
                           implicit user-item matrix, k nearest neighbours.
* PureSVDRecommender     - matrix-factorisation CF (truncated SVD of the user-item matrix,
                           Cremonesi et al., 2010).

All models score every movie for a user and never recommend a movie the user already
rated in the training data.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds


# --------------------------------------------------------------------------- data split
def temporal_split(ratings, test_frac=0.2, min_train=5):
    """Per-user temporal hold-out: each user's most recent `test_frac` ratings go to test."""
    ratings = ratings.sort_values(["userId", "timestamp"])
    rank = ratings.groupby("userId").cumcount()
    size = ratings.groupby("userId").userId.transform("size")
    n_test = np.floor(size * test_frac).astype(int)
    is_test = rank >= (size - n_test)
    is_test &= (size - n_test) >= min_train
    return ratings[~is_test].copy(), ratings[is_test].copy()


class Index:
    """Maps raw ids to matrix rows/cols."""

    def __init__(self, train, all_movie_ids):
        self.users = np.sort(train.userId.unique())
        self.items = np.sort(np.asarray(all_movie_ids))
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.m2j = {m: j for j, m in enumerate(self.items)}

    def matrix(self, df, value="implicit"):
        rows = df.userId.map(self.u2i).values
        cols = df.movieId.map(self.m2j).values
        vals = np.ones(len(df)) if value == "implicit" else df[value].values.astype(float)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(self.users), len(self.items)))


# --------------------------------------------------------------------------- models
class BaseRecommender:
    name = "base"

    def fit(self, train, index):
        self.index = index
        self.X = index.matrix(train)
        return self

    def score_user(self, uid):
        raise NotImplementedError

    def recommend(self, uid, n=10, candidates_mask=None, return_scores=False):
        s = self.score_user(uid).astype(float).copy()
        u = self.index.u2i[uid]
        seen = self.X[u].indices
        s[seen] = -np.inf
        if candidates_mask is not None:
            s[~candidates_mask] = -np.inf
        top = np.argpartition(-s, min(n, len(s) - 1))[:n]
        top = top[np.argsort(-s[top])]
        top = top[np.isfinite(s[top])]
        ids = self.index.items[top]
        return (ids, s[top]) if return_scores else ids


class PopularityRecommender(BaseRecommender):
    name = "Popularity (baseline)"

    def fit(self, train, index):
        super().fit(train, index)
        self.pop = np.asarray(self.X.sum(axis=0)).ravel()
        return self

    def score_user(self, uid):
        return self.pop


class ItemKNNRecommender(BaseRecommender):
    name = "Item-kNN CF"

    def __init__(self, k=50):
        self.k = k

    def fit(self, train, index):
        super().fit(train, index)
        X = self.X.tocsc().astype(float)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        Xn = X @ sp.diags(1.0 / norms)
        S = (Xn.T @ Xn).tocsr()
        S.setdiag(0)
        S.eliminate_zeros()
        # keep top-k neighbours per item
        S = S.tolil()
        for j in range(S.shape[0]):
            row, data = S.rows[j], S.data[j]
            if len(data) > self.k:
                keep = np.argsort(data)[-self.k:]
                S.rows[j] = [row[i] for i in sorted(keep)]
                S.data[j] = [data[i] for i in sorted(keep)]
        self.S = S.tocsr()
        return self

    def score_user(self, uid):
        u = self.index.u2i[uid]
        return np.asarray((self.X[u] @ self.S).todense()).ravel()


class PureSVDRecommender(BaseRecommender):
    name = "PureSVD CF"

    def __init__(self, factors=50):
        self.factors = factors

    def fit(self, train, index):
        super().fit(train, index)
        U, s, Vt = svds(self.X.astype(float), k=self.factors)
        self.Q = Vt.T                                     # item factors
        self.P = (self.X @ self.Q)                        # user = sum of item factors
        return self

    def score_user(self, uid):
        u = self.index.u2i[uid]
        return self.P[u] @ self.Q.T


# --------------------------------------------------------------------------- metrics
def ndcg_at_k(rec, relevant, k=10):
    rec = list(rec)[:k]
    gains = [1.0 if r in relevant else 0.0 for r in rec]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def recall_at_k(rec, relevant, k=10):
    if not relevant:
        return 0.0
    return len(set(list(rec)[:k]) & relevant) / len(relevant)


def precision_at_k(rec, relevant, k=10):
    return len(set(list(rec)[:k]) & relevant) / k


def evaluate(model, test, k=10, like_threshold=4.0, users=None):
    """Mean nDCG@k / Recall@k / Precision@k over users with >=1 relevant test item.
    Also returns catalogue coverage (share of movies that appear in any top-k list)."""
    rel = (test[test.rating >= like_threshold]
           .groupby("userId").movieId.apply(set))
    rel = rel[rel.index.isin(model.index.u2i)]
    if users is not None:
        rel = rel[rel.index.isin(users)]
    rows, shown = [], set()
    for uid, relevant in rel.items():
        rec = model.recommend(uid, n=k)
        shown.update(rec)
        rows.append({"userId": uid,
                     f"nDCG@{k}": ndcg_at_k(rec, relevant, k),
                     f"Recall@{k}": recall_at_k(rec, relevant, k),
                     f"Precision@{k}": precision_at_k(rec, relevant, k)})
    per_user = pd.DataFrame(rows)
    summary = per_user.drop(columns="userId").mean().to_dict()
    summary["Coverage"] = len(shown) / len(model.index.items)
    summary["Users evaluated"] = len(per_user)
    return summary, per_user
