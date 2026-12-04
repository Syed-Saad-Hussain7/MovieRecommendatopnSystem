"""Offline evaluation for MASH (proposal-stage experiments).

Run from the project root:   python evaluation/evaluate.py
Writes outputs/evaluation_results.json and outputs/evaluation_*.csv

Every model is fitted on the TRAINING split only (popularity, weighted rating, means, similarity).
Experiments
  E1  Rating prediction: global mean, user mean, item mean, user-based CF (all neighbours and k neighbours)
  E2  Top-N inside each user's held-out ratings (the notebook protocol), Popularity vs CF
  E3  Top-N over the whole unseen catalogue, Popularity vs Weighted rating vs CF vs Random, with
      catalogue coverage and long-tail share
  E4  Cold start: unseen movies in the test set, and simulated new users with 0/5/10/20 known ratings
Seeds: 42, 7, 13, 21, 99 (80/20 random row split, as in the notebook).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from recsys import Recommender, REL  # noqa: E402

SEEDS = [42, 7, 13, 21, 99]
KS = [10, 20, 50, 100]
N = 10

movies = pd.read_csv(ROOT / "dataset" / "movies.csv")
ratings = pd.read_csv(ROOT / "dataset" / "ratings.csv")


def rating_metrics(a, p):
    a, p = np.asarray(a), np.asarray(p)
    return float(np.abs(a - p).mean()), float(np.sqrt(((a - p) ** 2).mean()))


def e1_e2(rec, test, rel=REL):
    """Rating prediction and within-held-out top-N. Returns dict."""
    t = test[test.userId.isin(rec.uidx) & test.movieId.isin(rec.iidx)].copy()
    t["u"] = t.userId.map(rec.uidx)
    t["i"] = t.movieId.map(rec.iidx)
    Pall, okall = rec.predict_matrix_all()
    t["cf_all"] = Pall[t.u, t.i]
    t["ok"] = okall[t.u, t.i]
    sub = t[t.ok].copy()                       # the ratings CF can score (comparison set)
    out = {"n_test": int(len(test)), "n_scored": int(len(sub)),
           "coverage": float(len(sub) / len(test))}
    gm = rec.global_mean
    sub["global"] = gm
    sub["user_mean"] = sub.userId.map(rec.user_mean)
    sub["item_mean"] = sub.movieId.map(rec.item_mean)
    for name in ["global", "user_mean", "item_mean", "cf_all"]:
        mae, rmse = rating_metrics(sub.rating, sub[name])
        out[name] = {"MAE": mae, "RMSE": rmse}
    for k in KS:
        Pk, okk = rec.predict_matrix_all(k=k)
        s = sub[okk[sub.u, sub.i]]
        mae, rmse = rating_metrics(s.rating, Pk[s.u, s.i])
        # same ratings as CF-all for a fair compare, fallback = user mean when k-NN has no neighbour
        pk = np.where(okk[sub.u, sub.i], Pk[sub.u, sub.i], sub.user_mean)
        mae_f, rmse_f = rating_metrics(sub.rating, pk)
        out[f"cf_k{k}"] = {"MAE": mae_f, "RMSE": rmse_f, "own_coverage": float(len(s) / len(test))}

    # within-held-out top-N (notebook protocol): candidates = CF-scorable held-out movies of the user
    sub["pop_count"] = sub.movieId.map(rec.item_count)
    sub["pop_wr"] = sub.movieId.map(rec.item_wr)
    res = {m: [] for m in ["cf_all", "pop_count", "item_mean", "pop_wr"]}
    for _, g in sub.groupby("userId"):
        relevant = int((g.rating >= rel).sum())
        if relevant == 0:
            continue
        for m in res:
            top = g.sort_values(m, ascending=False, kind="mergesort").head(N)
            hit = int((top.rating >= rel).sum())
            res[m].append((hit / len(top), hit / relevant))
    out["within_heldout"] = {m: {"P@10": float(np.mean([a for a, _ in v])),
                                 "R@10": float(np.mean([b for _, b in v])), "users": len(v)}
                             for m, v in res.items()}
    out["relevant_share"] = float((sub.rating >= rel).mean())
    return out


def e3(rec, test, seed, rel_thr=REL):
    """Top-N over the whole unseen catalogue."""
    rng = np.random.default_rng(seed)
    rel = test[test.rating >= rel_thr].groupby("userId")["movieId"].apply(set).to_dict()
    n_items = len(rec.items)
    counts = rec.item_count.sort_values(ascending=False)
    head = set(counts.index[: int(0.2 * n_items)])
    methods = ["popularity", "weighted_rating", "user_cf", "random"]
    hits = {m: [] for m in methods}
    recs = {m: [] for m in methods}
    for u in rec.users:
        if u not in rel:
            continue
        seen = set(rec.seen(u))
        lists = {
            "popularity": list(rec.popularity(u, N, "count").index),
            "weighted_rating": list(rec.popularity(u, N, "wr").index),
            "user_cf": list(rec.recommend_cf(u, N)["movieId"]),
        }
        pool = [m for m in rec.items if m not in seen]
        lists["random"] = list(rng.choice(pool, N, replace=False))
        for m in methods:
            h = len(set(lists[m]) & rel[u])
            hits[m].append((h / N, h / len(rel[u])))
            recs[m].extend(lists[m])
    out = {}
    for m in methods:
        r = recs[m]
        out[m] = {"P@10": float(np.mean([a for a, _ in hits[m]])),
                  "R@10": float(np.mean([b for _, b in hits[m]])),
                  "catalogue_coverage": float(len(set(r)) / n_items),
                  "tail_share": float(np.mean([x not in head for x in r])),
                  "mean_train_ratings_of_recs": float(np.mean([rec.item_count.get(x, 0) for x in r])),
                  "users": len(hits[m])}
    return out


def e4_items(rec, test):
    unseen = ~test.movieId.isin(rec.iidx)
    return {"test_ratings_on_unseen_movies": int(unseen.sum()),
            "share": float(unseen.mean()),
            "distinct_unseen_movies": int(test[unseen].movieId.nunique())}


def e4_users(seed=42, reveal=(0, 5, 10, 20)):
    """Simulate new users: 20% of users are removed from training; reveal m of their ratings."""
    rng = np.random.default_rng(seed)
    users = np.sort(ratings.userId.unique())
    cold = rng.choice(users, int(0.2 * len(users)), replace=False)
    base = ratings[~ratings.userId.isin(cold)]
    rec = Recommender(movies, base)  # warm users keep all their ratings
    out = {}
    for m in reveal:
        pr, cr = [], []
        for u in cold:
            g = ratings[ratings.userId == u].sample(frac=1, random_state=int(u) + seed)
            shown, rest = g.head(m), g.iloc[m:]
            rel = set(rest[rest.rating >= REL].movieId)
            if not rel:
                continue
            seen = set(shown.movieId)
            pop = [x for x in rec.item_count.sort_values(ascending=False).index if x not in seen][:N]
            pr.append(len(set(pop) & rel) / N)
            if m > 0:
                cf = rec.recommend_new_user(dict(zip(shown.movieId, shown.rating)), N)
                ids = list(cf["movieId"]) if len(cf) else []
                cr.append(len(set(ids) & rel) / N)
        out[f"known_{m}"] = {"popularity_P@10": float(np.mean(pr)),
                             "cf_P@10": float(np.mean(cr)) if cr else None,
                             "users": len(pr)}
    return out


def main():
    t0 = time.time()
    all_seeds = {}
    for s in SEEDS:
        train, test = train_test_split(ratings, test_size=0.2, random_state=s)
        rec = Recommender(movies, train)
        r = e1_e2(rec, test)
        r["catalogue"] = e3(rec, test, s)
        r["cold_items"] = e4_items(rec, test)
        r["n_train"], r["n_test"] = int(len(train)), int(len(test))
        all_seeds[str(s)] = r
        print(f"seed {s} done  ({time.time() - t0:.0f}s)", flush=True)

    def agg(path):
        vals = []
        for s in SEEDS:
            x = all_seeds[str(s)]
            for p in path:
                x = x[p]
            vals.append(x)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "values": vals}

    summary = {"rating_prediction": {}, "within_heldout": {}, "catalogue": {}}
    for m in ["global", "user_mean", "item_mean", "cf_all"] + [f"cf_k{k}" for k in KS]:
        summary["rating_prediction"][m] = {q: agg([m, q]) for q in ["MAE", "RMSE"]}
    summary["rating_prediction"]["coverage"] = agg(["coverage"])
    for m in ["cf_all", "pop_count", "item_mean", "pop_wr"]:
        summary["within_heldout"][m] = {q: agg(["within_heldout", m, q]) for q in ["P@10", "R@10"]}
    for m in ["popularity", "weighted_rating", "user_cf", "random"]:
        summary["catalogue"][m] = {q: agg(["catalogue", m, q]) for q in
                                   ["P@10", "R@10", "catalogue_coverage", "tail_share", "mean_train_ratings_of_recs"]}
    summary["relevant_share"] = agg(["relevant_share"])
    summary["cold_items_share"] = agg(["cold_items", "share"])
    result = {"seeds": SEEDS, "per_seed": all_seeds, "summary": summary,
              "cold_users_seed42": e4_users(42)}

    outdir = ROOT / "outputs"
    outdir.mkdir(exist_ok=True)
    (outdir / "evaluation_results.json").write_text(json.dumps(result, indent=2))
    rows = []
    for m, d in summary["rating_prediction"].items():
        if m != "coverage":
            rows.append([m, d["MAE"]["mean"], d["MAE"]["std"], d["RMSE"]["mean"], d["RMSE"]["std"]])
    pd.DataFrame(rows, columns=["method", "MAE_mean", "MAE_std", "RMSE_mean", "RMSE_std"]).round(4).to_csv(
        outdir / "evaluation_rating_prediction.csv", index=False)
    rows = []
    for m, d in summary["catalogue"].items():
        rows.append([m] + [round(d[q]["mean"], 4) for q in d])
    pd.DataFrame(rows, columns=["method"] + list(summary["catalogue"]["popularity"])).to_csv(
        outdir / "evaluation_catalogue_topn.csv", index=False)
    print(json.dumps(result["summary"], indent=1)[:200], "...")
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
