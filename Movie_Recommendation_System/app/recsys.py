"""Core recommendation logic for MASH (shared by the Flask app and evaluation script).

All models here are fitted on a *training* ratings table only.
Methods:
  * Popularity (rating count) and weighted rating (IMDb-style shrinkage)
  * User-based collaborative filtering (cosine similarity, missing = 0)
  * Cold-start helpers (genre-based new user, fold-in new user, genre-based new movie)
"""
import numpy as np
import pandas as pd

M_WR = 50          # minimum votes for the weighted-rating formula
REL = 4.0          # a rating >= 4.0 counts as "liked"


class Recommender:
    def __init__(self, movies, train, k=30, min_support=3):
        self.movies = movies.set_index("movieId")
        self.train = train
        self.k = k
        self.min_support = min_support

        self.users = np.sort(train["userId"].unique())
        self.items = np.sort(train["movieId"].unique())
        self.uidx = {u: i for i, u in enumerate(self.users)}
        self.iidx = {m: i for i, m in enumerate(self.items)}

        r = np.zeros((len(self.users), len(self.items)), dtype=np.float64)
        ui = train["userId"].map(self.uidx).to_numpy()
        ii = train["movieId"].map(self.iidx).to_numpy()
        r[ui, ii] = train["rating"].to_numpy()
        self.R = r
        self.M = (r > 0).astype(np.float64)

        norms = np.linalg.norm(r, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        rn = r / norms
        self.S = rn @ rn.T
        np.fill_diagonal(self.S, 0.0)          # a user is never their own neighbour

        self.global_mean = train["rating"].mean()
        self.user_mean = train.groupby("userId")["rating"].mean()
        stats = train.groupby("movieId")["rating"].agg(["count", "mean"])
        self.item_count = stats["count"]
        self.item_mean = stats["mean"]
        v, mean_r = stats["count"], stats["mean"]
        self.item_wr = (v / (v + M_WR)) * mean_r + (M_WR / (v + M_WR)) * self.global_mean

    # ---------- popularity family ----------
    def popularity(self, user=None, n=10, by="count", exclude_seen=True):
        s = {"count": self.item_count, "wr": self.item_wr}[by]
        if by == "wr":
            s = s[self.item_count >= M_WR]
        if exclude_seen and user is not None:
            s = s.drop(self.seen(user), errors="ignore")
        return s.sort_values(ascending=False, kind="mergesort").head(n)

    def seen(self, user):
        if user not in self.uidx:
            return []
        row = self.M[self.uidx[user]]
        return self.items[row > 0]

    # ---------- collaborative filtering ----------
    def predict_matrix_all(self, k=None):
        """Weighted-mean prediction using ALL other users (notebook protocol) when k is None,
        otherwise the k most similar users. Returns (P, ok) with ok = prediction exists."""
        S = self.S
        if k is not None:
            S = self._topk(S, k)
        num = S @ self.R
        den = np.abs(S) @ self.M
        ok = den > 0
        P = np.full(num.shape, np.nan)
        P[ok] = np.clip(num[ok] / den[ok], 0.5, 5.0)
        return P, ok

    @staticmethod
    def _topk(S, k):
        out = np.zeros_like(S)
        idx = np.argpartition(-S, kth=min(k, S.shape[1] - 1) - 1, axis=1)[:, :k]
        rows = np.arange(S.shape[0])[:, None]
        out[rows, idx] = S[rows, idx]
        return out

    def _cf_scores(self, sims, k=None, min_support=None):
        """sims: similarity of the target to every training user (len = n_users)."""
        k = k or self.k
        min_support = self.min_support if min_support is None else min_support
        top = np.argpartition(-sims, kth=k - 1)[:k]
        w = np.zeros_like(sims)
        w[top] = np.clip(sims[top], 0, None)
        num = w @ self.R
        den = w @ self.M
        support = (self.M[top] > 0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pred = np.where(den > 0, num / den, np.nan)
        pred = np.where(support >= min_support, pred, np.nan)
        return pred, support

    def recommend_cf(self, user, n=10, k=None, min_support=None):
        """Personalised top-N for a known user. Returns a DataFrame with explanation."""
        u = self.uidx[user]
        pred, support = self._cf_scores(self.S[u], k, min_support)
        pred[self.M[u] > 0] = np.nan                        # never recommend seen films
        order = np.argsort(-np.nan_to_num(pred, nan=-1), kind="mergesort")[:n]
        order = [j for j in order if not np.isnan(pred[j])]
        return self._format(order, pred, support)

    def recommend_new_user(self, ratings_dict, n=10, k=None, min_support=None):
        """Fold-in a brand-new user from a few ratings {movieId: rating}."""
        v = np.zeros(len(self.items))
        for m, r in ratings_dict.items():
            if m in self.iidx:
                v[self.iidx[m]] = r
        if not v.any():
            return pd.DataFrame()
        sims = (self.R / np.where(np.linalg.norm(self.R, axis=1, keepdims=True) == 0, 1,
                                  np.linalg.norm(self.R, axis=1, keepdims=True))) @ (v / np.linalg.norm(v))
        pred, support = self._cf_scores(sims, k, min_support)
        pred[v > 0] = np.nan
        order = np.argsort(-np.nan_to_num(pred, nan=-1), kind="mergesort")[:n]
        order = [j for j in order if not np.isnan(pred[j])]
        return self._format(order, pred, support)

    def _format(self, order, pred, support):
        rows = []
        for j in order:
            mid = self.items[j]
            rows.append({
                "movieId": int(mid),
                "title": self.movies.loc[mid, "title"],
                "genres": self.movies.loc[mid, "genres"],
                "predicted_rating": round(float(pred[j]), 2),
                "neighbours": int(support[j]),
                "reason": f"Rated by {int(support[j])} of this user's {self.k} most similar users; "
                          f"their similarity-weighted average is {pred[j]:.2f}",
            })
        return pd.DataFrame(rows)

    # ---------- cold start ----------
    def recommend_genres(self, genres, n=10):
        """New user who only names favourite genres -> weighted-rating ranking inside those genres."""
        g = self.movies["genres"].str.split("|")
        mask = g.apply(lambda x: any(a in x for a in genres))
        ids = [m for m in self.item_wr.index if m in mask.index and mask.loc[m] and self.item_count[m] >= M_WR]
        s = self.item_wr.loc[ids].sort_values(ascending=False).head(n)
        return [{"movieId": int(m), "title": self.movies.loc[m, "title"], "genres": self.movies.loc[m, "genres"],
                 "score": round(float(v), 2), "reason": "Best weighted rating among films of your chosen genres"}
                for m, v in s.items()]

    def similar_by_genre(self, genres, n=10):
        """New movie with no ratings: find rated films with the most similar genre set (Jaccard)."""
        target = set(genres)
        rows = []
        for m in self.item_count.index:
            gs = set(self.movies.loc[m, "genres"].split("|"))
            j = len(target & gs) / len(target | gs) if target | gs else 0
            if j > 0:
                rows.append((j, self.item_count[m], m))
        rows.sort(key=lambda x: (-x[0], -x[1]))
        out = rows[:n]
        sel = [m for _, _, m in out]
        est = float(self.item_wr.loc[sel].mean()) if sel else float(self.global_mean)
        return est, [{"title": self.movies.loc[m, "title"], "genres": self.movies.loc[m, "genres"],
                      "similarity": round(j, 2), "ratings": int(c)} for j, c, m in out]
