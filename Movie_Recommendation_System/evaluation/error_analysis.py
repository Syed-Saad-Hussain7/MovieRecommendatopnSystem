"""Error analysis of user-based CF (seed 42, 80/20 split, all neighbours).
Run from the project root:  python evaluation/error_analysis.py
Writes outputs/error_analysis.json, outputs/error_examples.csv and outputs/figures/residuals.png
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from recsys import Recommender  # noqa: E402

SEED = 42
movies = pd.read_csv(ROOT / "dataset" / "movies.csv")
ratings = pd.read_csv(ROOT / "dataset" / "ratings.csv")
train, test = train_test_split(ratings, test_size=0.2, random_state=SEED)
rec = Recommender(movies, train)
P, ok = rec.predict_matrix_all()

t = test[test.userId.isin(rec.uidx) & test.movieId.isin(rec.iidx)].copy()
t["u"], t["i"] = t.userId.map(rec.uidx), t.movieId.map(rec.iidx)
t = t[ok[t.u, t.i]].copy()
t["pred"] = P[t.u, t.i]
t["err"] = t.pred - t.rating                       # positive = over-prediction
t["abs_err"] = t.err.abs()
t["user_mean"] = t.userId.map(rec.user_mean)
t["abs_err_user_mean"] = (t.user_mean - t.rating).abs()
t["user_n"] = t.userId.map(train.groupby("userId").size())
t["movie_n"] = t.movieId.map(rec.item_count)
t["support"] = ok.sum(axis=0)[t.i] if False else (rec.M[:, t.i.values] > 0).sum(axis=0)

def stats(g):
    return {"n": int(len(g)), "MAE": float(g.abs_err.mean()), "RMSE": float(np.sqrt((g.err ** 2).mean())),
            "bias": float(g.err.mean()), "MAE_user_mean_baseline": float(g.abs_err_user_mean.mean())}

out = {"n": int(len(t)), "overall": stats(t)}
out["residual"] = {
    "mean": float(t.err.mean()), "std": float(t.err.std()),
    "quantiles": {str(q): float(t.err.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
    "within_0.5": float((t.abs_err <= 0.5).mean()), "within_1.0": float((t.abs_err <= 1.0).mean()),
    "over_2.0": float((t.abs_err > 2.0).mean()),
}
out["by_actual_rating"] = {str(r): stats(g) for r, g in t.groupby("rating")}
bins = [(20, 49), (50, 99), (100, 199), (200, 10 ** 6)]
out["by_user_activity"] = {}
for lo, hi in bins:
    g = t[(t.user_n >= lo) & (t.user_n <= hi)]
    out["by_user_activity"][f"{lo}-{hi if hi < 10**6 else '+'}"] = {**stats(g), "users": int(g.userId.nunique())}
mbins = [(1, 4), (5, 19), (20, 49), (50, 10 ** 6)]
out["by_movie_popularity"] = {}
for lo, hi in mbins:
    g = t[(t.movie_n >= lo) & (t.movie_n <= hi)]
    out["by_movie_popularity"][f"{lo}-{hi if hi < 10**6 else '+'}"] = stats(g)
gm = t.merge(movies[["movieId", "genres"]], on="movieId").assign(g=lambda d: d.genres.str.split("|")).explode("g")
out["by_genre"] = {k: stats(g) for k, g in gm.groupby("g") if len(g) >= 300 and k != "(no genres listed)"}
out["by_neighbour_support"] = {}
for lo, hi in [(1, 2), (3, 9), (10, 29), (30, 10 ** 6)]:
    g = t[(t.support >= lo) & (t.support <= hi)]
    out["by_neighbour_support"][f"{lo}-{hi if hi < 10**6 else '+'}"] = stats(g)

ex = t.sort_values("abs_err", ascending=False).head(10).merge(movies[["movieId", "title"]], on="movieId")
ex = ex[["userId", "title", "rating", "pred", "user_mean", "user_n", "movie_n", "support"]]
ex.columns = ["user", "movie", "actual", "predicted", "user_mean", "user_ratings", "movie_ratings", "neighbours_that_rated"]
ex["predicted"] = ex.predicted.round(2); ex["user_mean"] = ex.user_mean.round(2)
ex.to_csv(ROOT / "outputs" / "error_examples.csv", index=False)
out["examples"] = ex.to_dict("records")

figdir = ROOT / "outputs" / "figures"; figdir.mkdir(exist_ok=True)
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(t.err, bins=np.arange(-4.25, 4.5, 0.5), color="#1F3864", edgecolor="white")
    ax[0].set_title("Residuals (predicted - actual)"); ax[0].set_xlabel("stars"); ax[0].set_ylabel("test ratings")
    byr = t.groupby("rating").err.mean()
    ax[1].bar(byr.index.astype(str), byr.values, color="#C0504D")
    ax[1].axhline(0, color="black", lw=0.8); ax[1].set_title("Mean residual by actual rating"); ax[1].set_xlabel("actual rating")
    plt.tight_layout(); plt.savefig(figdir / "residuals.png", dpi=160); plt.close()
except Exception as e:  # matplotlib is optional here
    print("figure skipped:", e)
(ROOT / "outputs" / "error_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("n", "overall", "residual")}, indent=1))
for k in ("by_user_activity", "by_movie_popularity", "by_neighbour_support"):
    print(k); [print(" ", a, {x: round(y, 4) for x, y in b.items()}) for a, b in out[k].items()]
print("by_actual_rating"); [print(" ", a, round(b["MAE"], 3), round(b["bias"], 3), b["n"]) for a, b in out["by_actual_rating"].items()]
gs = sorted(out["by_genre"].items(), key=lambda kv: kv[1]["MAE"]); print("genre best", [(a, round(b["MAE"], 3)) for a, b in gs[:3]], "worst", [(a, round(b["MAE"], 3)) for a, b in gs[-3:]])
print(ex.to_string())
