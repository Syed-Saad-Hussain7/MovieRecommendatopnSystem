"""Robustness and sensitivity experiments for MASH (Section 9 of the proposal).
Run from the project root:  python evaluation/robustness.py        (takes several minutes)
Writes outputs/robustness_results.json
Experiments: R3 mean-centred similarity, R4 support threshold, R5 relevance threshold,
R6 split strategy, R7 training size, R8 removed / noisy ratings, R9 light vs heavy users.
All models are fitted on training data only.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app")); sys.path.insert(0, str(ROOT / "evaluation"))
from recsys import Recommender, REL  # noqa: E402
import evaluate as ev  # noqa: E402

movies, ratings = ev.movies, ev.ratings
SEEDS5, SEEDS3, N = [42, 7, 13, 21, 99], [42, 7, 13], 10
OUT = {}

def split(seed, frac=0.2):
    return train_test_split(ratings, test_size=frac, random_state=seed)

def mm(a, p):
    a, p = np.asarray(a), np.asarray(p)
    return float(np.abs(a - p).mean()), float(np.sqrt(((a - p) ** 2).mean()))

def agg(vals):
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "values": [float(v) for v in vals]}

# ---------- centred similarities ----------
def centred_model(rec, kind):
    R, M = rec.R, rec.M
    mu = R.sum(1) / np.maximum(M.sum(1), 1)
    Rc = (R - mu[:, None]) * M
    if kind == "centred_cosine":
        n = np.linalg.norm(Rc, axis=1, keepdims=True); n[n == 0] = 1
        S = (Rc / n) @ (Rc / n).T
    else:  # Pearson over co-rated items with significance weighting (50)
        num = Rc @ Rc.T
        A = (Rc ** 2) @ M.T
        den = np.sqrt(A * A.T)
        S = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        S *= np.minimum(M @ M.T, 50) / 50.0
    np.fill_diagonal(S, 0.0)
    return S, Rc, mu

def centred_predict(S, Rc, M, mu, k=None):
    if k:
        S = Recommender._topk(S, k)
    num, den = S @ Rc, np.abs(S) @ M
    ok = den > 0
    P = mu[:, None] + np.where(ok, num / np.maximum(den, 1e-12), 0.0)
    return np.clip(P, 0.5, 5.0), ok

def centred_topn_scores(S, Rc, M, mu, u, k=30, min_support=3):
    top = np.argpartition(-S[u], kth=k - 1)[:k]
    w = np.clip(S[u, top], 0, None)
    num, den = w @ Rc[top], w @ M[top]
    support = (M[top] > 0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pred = np.where(den > 0, mu[u] + num / den, np.nan)
    return np.where(support >= min_support, pred, np.nan)

def topn_eval(rec, test, score_fn, rel_thr=REL):
    rel = test[test.rating >= rel_thr].groupby("userId")["movieId"].apply(set).to_dict()
    head = set(rec.item_count.sort_values(ascending=False).index[: int(0.2 * len(rec.items))])
    pr, rc, recs = [], [], []
    for u in rec.users:
        if u not in rel:
            continue
        sc = score_fn(u).copy()
        sc[rec.M[rec.uidx[u]] > 0] = np.nan
        order = np.argsort(-np.nan_to_num(sc, nan=-1e9), kind="mergesort")[:N]
        ids = [rec.items[j] for j in order if not np.isnan(sc[j])]
        h = len(set(ids) & rel[u]); pr.append(h / N); rc.append(h / len(rel[u])); recs += ids
    return {"P@10": float(np.mean(pr)), "R@10": float(np.mean(rc)),
            "coverage": len(set(recs)) / len(rec.items), "tail_share": float(np.mean([x not in head for x in recs])) if recs else 0.0}

def cf_scores_fn(rec):
    def f(u):
        pred, _ = rec._cf_scores(rec.S[rec.uidx[u]])
        return pred
    return f

def rating_eval(rec, test, common_mask_from=None):
    """MAE/RMSE of baselines and CF variants on the ratings plain CF can score."""
    t = test[test.userId.isin(rec.uidx) & test.movieId.isin(rec.iidx)].copy()
    t["u"], t["i"] = t.userId.map(rec.uidx), t.movieId.map(rec.iidx)
    Pall, ok = rec.predict_matrix_all()
    t = t[ok[t.u, t.i]]
    um = t.userId.map(rec.user_mean).to_numpy()
    res = {"n": int(len(t)), "global": mm(t.rating, np.full(len(t), rec.global_mean)),
           "user_mean": mm(t.rating, um), "item_mean": mm(t.rating, t.movieId.map(rec.item_mean)),
           "cf": mm(t.rating, Pall[t.u, t.i])}
    for kind in ("centred_cosine", "pearson"):
        S, Rc, mu = centred_model(rec, kind)
        for k in (None, 50):
            P, ok2 = centred_predict(S, Rc, rec.M, mu, k)
            p = np.where(ok2[t.u, t.i], P[t.u, t.i], um)
            res[f"{kind}{'' if k is None else '_k50'}"] = mm(t.rating, p)
    return res

t0 = time.time()
def log(msg): print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

# ---------- R3 mean-centred similarity (5 seeds) ----------
r3 = {}
for s in SEEDS5:
    tr, te = split(s); rec = Recommender(movies, tr)
    r = rating_eval(rec, te)
    for kind in ("centred_cosine", "pearson"):
        S, Rc, mu = centred_model(rec, kind)
        r[f"topn_{kind}"] = topn_eval(rec, te, lambda u, S=S, Rc=Rc, mu=mu: centred_topn_scores(S, Rc, rec.M, mu, rec.uidx[u]))
    r["topn_cf"] = topn_eval(rec, te, cf_scores_fn(rec))
    r3[str(s)] = r
    log(f"R3 seed {s}")
meth = ["global", "user_mean", "item_mean", "cf", "centred_cosine", "centred_cosine_k50", "pearson", "pearson_k50"]
OUT["R3_mean_centred"] = {m: {q: agg([r3[str(s)][m][i] for s in SEEDS5]) for q, i in (("MAE", 0), ("RMSE", 1))} for m in meth}
OUT["R3_mean_centred"]["topn"] = {m: {q: agg([r3[str(s)][m][q] for s in SEEDS5]) for q in ("P@10", "R@10", "coverage", "tail_share")}
                                   for m in ("topn_cf", "topn_centred_cosine", "topn_pearson")}

# ---------- R4 support threshold (3 seeds) ----------
r4 = {}
for sup in (1, 2, 3, 5, 10):
    vals = []
    for s in SEEDS3:
        tr, te = split(s); rec = Recommender(movies, tr, k=30, min_support=sup)
        vals.append(topn_eval(rec, te, cf_scores_fn(rec)))
    r4[str(sup)] = {q: agg([v[q] for v in vals]) for q in vals[0]}
    log(f"R4 support {sup}")
OUT["R4_support_threshold"] = r4

# ---------- R5 relevance threshold (3 seeds) ----------
r5 = {}
for thr in (3.5, 4.0, 4.5):
    rows = {"within_pop": [], "within_wr": [], "within_cf": [], "cat_pop": [], "cat_cf": [], "share": []}
    for s in SEEDS3:
        tr, te = split(s); rec = Recommender(movies, tr)
        a = ev.e1_e2(rec, te, rel=thr); b = ev.e3(rec, te, s, rel_thr=thr)
        rows["within_pop"].append(a["within_heldout"]["pop_count"]["P@10"]); rows["within_wr"].append(a["within_heldout"]["pop_wr"]["P@10"])
        rows["within_cf"].append(a["within_heldout"]["cf_all"]["P@10"]); rows["share"].append(a["relevant_share"])
        rows["cat_pop"].append(b["popularity"]["P@10"]); rows["cat_cf"].append(b["user_cf"]["P@10"])
    r5[str(thr)] = {k: agg(v) for k, v in rows.items()}
    log(f"R5 threshold {thr}")
OUT["R5_relevance_threshold"] = r5

# ---------- R6 split strategies ----------
def make_split(kind, seed):
    if kind == "random":
        return split(seed)
    if kind == "per_user_random":
        te = ratings.groupby("userId", group_keys=False).sample(frac=0.2, random_state=seed)
        return ratings.drop(te.index), te
    if kind == "chronological":
        r = ratings.sort_values("timestamp", kind="mergesort"); c = int(0.8 * len(r))
        return r.iloc[:c], r.iloc[c:]
    r = ratings.sort_values(["userId", "timestamp"], kind="mergesort")      # per_user_chronological
    rank = r.groupby("userId").cumcount() / r.groupby("userId")["userId"].transform("size")
    return r[rank < 0.8], r[rank >= 0.8]

r6 = {}
for kind in ("random", "per_user_random", "chronological", "per_user_chronological"):
    seeds = SEEDS3 if kind in ("random", "per_user_random") else [42]
    rows = []
    for s in seeds:
        tr, te = make_split(kind, s); rec = Recommender(movies, tr)
        a = ev.e1_e2(rec, te); b = ev.e3(rec, te, s)
        rows.append({"n_test": len(te), "coverage": a["coverage"], "global_MAE": a["global"]["MAE"], "user_mean_MAE": a["user_mean"]["MAE"],
                     "item_mean_MAE": a["item_mean"]["MAE"], "cf_MAE": a["cf_all"]["MAE"], "cf_RMSE": a["cf_all"]["RMSE"],
                     "within_cf_P10": a["within_heldout"]["cf_all"]["P@10"], "within_pop_P10": a["within_heldout"]["pop_count"]["P@10"],
                     "cat_pop_P10": b["popularity"]["P@10"], "cat_cf_P10": b["user_cf"]["P@10"],
                     "cold_item_share": float((~te.movieId.isin(rec.iidx)).mean())})
    r6[kind] = {k: agg([r[k] for r in rows]) for k in rows[0]}
    log(f"R6 {kind}")
OUT["R6_split_strategy"] = r6

# ---------- R7 training size, R8 removed / noisy ratings (3 seeds) ----------
def eval_basic(tr, te):
    rec = Recommender(movies, tr); a = ev.e1_e2(rec, te)
    return {"coverage": a["coverage"], "n_scored": a["n_scored"], "user_mean_MAE": a["user_mean"]["MAE"], "item_mean_MAE": a["item_mean"]["MAE"],
            "global_MAE": a["global"]["MAE"], "cf_MAE": a["cf_all"]["MAE"], "cf_RMSE": a["cf_all"]["RMSE"]}
r7, r8 = {}, {}
for frac in (0.5, 0.6, 0.7, 0.8):
    rows = []
    for s in SEEDS3:
        tr, te = split(s); keep = tr.sample(frac=frac / 0.8, random_state=s) if frac < 0.8 else tr
        rows.append(eval_basic(keep, te))
    r7[f"{int(frac*100)}%"] = {k: agg([r[k] for r in rows]) for k in rows[0]}
    log(f"R7 {frac}")
OUT["R7_training_size"] = r7
for name, fn in (("remove_10%", lambda tr, s: tr.sample(frac=0.9, random_state=s)),
                 ("remove_30%", lambda tr, s: tr.sample(frac=0.7, random_state=s)),
                 ("noise_20%", None)):
    rows = []
    for s in SEEDS3:
        tr, te = split(s)
        if fn:
            tr2 = fn(tr, s)
        else:
            rng = np.random.default_rng(s); tr2 = tr.copy()
            idx = rng.random(len(tr2)) < 0.2
            noisy = tr2.loc[idx, "rating"] + rng.normal(0, 1.0, idx.sum())
            tr2.loc[idx, "rating"] = np.clip(np.round(noisy * 2) / 2, 0.5, 5.0)
        rows.append(eval_basic(tr2, te))
    r8[name] = {k: agg([r[k] for r in rows]) for k in rows[0]}
    log(f"R8 {name}")
OUT["R8_removed_or_noisy"] = r8

# ---------- R9 light vs heavy users (3 seeds) ----------
groups = {"light (<50 train ratings)": (0, 49), "medium (50-199)": (50, 199), "heavy (200+)": (200, 10 ** 6)}
r9 = {g: {"pop": [], "cf": [], "users": []} for g in groups}
for s in SEEDS3:
    tr, te = split(s); rec = Recommender(movies, tr); cnt = tr.groupby("userId").size()
    rel = te[te.rating >= REL].groupby("userId")["movieId"].apply(set).to_dict()
    for g, (lo, hi) in groups.items():
        hp, hc, n = [], [], 0
        for u in rec.users:
            if u not in rel or not (lo <= cnt[u] <= hi):
                continue
            n += 1
            hp.append(len(set(rec.popularity(u, N, "count").index) & rel[u]) / N)
            hc.append(len(set(rec.recommend_cf(u, N)["movieId"]) & rel[u]) / N)
        r9[g]["pop"].append(np.mean(hp)); r9[g]["cf"].append(np.mean(hc)); r9[g]["users"].append(n)
    log(f"R9 seed {s}")
OUT["R9_user_groups"] = {g: {"popularity_P@10": agg(v["pop"]), "cf_P@10": agg(v["cf"]), "users": agg(v["users"])} for g, v in r9.items()}

(ROOT / "outputs" / "robustness_results.json").write_text(json.dumps(OUT, indent=2))
log("done")
