
import json
from flask import Flask, render_template, request, redirect, url_for, g
import pandas as pd
from pathlib import Path
from recsys import Recommender

app = Flask(__name__, template_folder="templates")

# Dataset connection
BASE_DIR = Path(__file__).resolve().parent.parent

movies = pd.read_csv(BASE_DIR / "dataset" / "movies.csv")
ratings = pd.read_csv(BASE_DIR / "dataset" / "ratings.csv")

# Recommendation engine (user-based collaborative filtering), fitted once at start-up
rec = Recommender(movies, ratings, k=30, min_support=3)
ALL_GENRES = sorted({g for gs in movies["genres"] for g in gs.split("|")} - {"(no genres listed)"})

# Offline evaluation results (created by evaluation/evaluate.py), used by the comparison page
EVAL_PATH = BASE_DIR / "outputs" / "evaluation_results.json"
FEEDBACK = []   # prototype only: kept in memory, lost when the server restarts


@app.context_processor
def inject_warning():
    return {"warning": g.get("warning")}


def pick_user():
    """Return a valid user id; warn on screen when the requested id is invalid."""
    raw = request.args.get("user_id")
    uid = request.args.get("user_id", default=None, type=int)
    if uid in rec.uidx:
        return uid
    if raw not in (None, ""):
        g.warning = (f"User id '{raw}' was not found (valid ids are {int(rec.users[0])}-{int(rec.users[-1])}); "
                     f"showing user {int(rec.users[0])} instead.")
    return int(rec.users[0])

# Homepage
@app.route("/")
def home():
    return render_template("index.html")



@app.route("/dashboard")
def dashboard():
    total_movies = len(movies)
    total_users = ratings["userId"].nunique()
    total_ratings = len(ratings)
    average_rating = round(ratings["rating"].mean(), 2)

    # Genre popularity
    genre_data = movies.assign(
        genres=movies["genres"].str.split("|")
    ).explode("genres")

    genre_data = genre_data[
        genre_data["genres"] != "(no genres listed)"
    ]

    # number of RATINGS per genre (a multi-genre film counts once per genre)
    rated = ratings.merge(genre_data[["movieId", "genres"]], on="movieId")
    genre_counts = rated["genres"].value_counts().head(10)

    # Rating distribution
    rating_counts = ratings["rating"].value_counts().sort_index()

    return render_template(
        "dashboard.html",
        total_movies=total_movies,
        total_users=total_users,
        total_ratings=total_ratings,
        average_rating=average_rating,
        genre_labels=genre_counts.index.tolist(),
        genre_values=genre_counts.values.tolist(),
        rating_labels=rating_counts.index.tolist(),
        rating_values=rating_counts.values.tolist()
    )



# Module 3-4: Recommendation Engine and Personalised Top-N
@app.route("/recommendations")
def recommendations():
    user = pick_user()
    n = min(max(request.args.get("n", default=10, type=int), 1), 20)
    recs = rec.recommend_cf(user, n=n)
    return render_template(
        "recommendations.html",
        user_ids=rec.users.tolist(), selected_user=user, n=n,
        recs=recs.to_dict("records"), k=rec.k, min_support=rec.min_support,
        rated=len(rec.seen(user)),
    )


@app.route("/engine")
def engine():
    user = pick_user()
    sims = pd.Series(rec.S[rec.uidx[user]], index=rec.users).sort_values(ascending=False).head(5)
    sparsity = 1 - len(ratings) / (len(rec.users) * len(rec.items))
    return render_template(
        "engine.html", user_ids=rec.users.tolist(), selected_user=user,
        neighbours=[{"user": int(u), "similarity": round(float(v), 3),
                     "ratings": int(rec.M[rec.uidx[u]].sum())} for u, v in sims.items()],
        n_users=len(rec.users), n_items=len(rec.items), sparsity=round(100 * sparsity, 1),
        k=rec.k, min_support=rec.min_support,
    )


# Module 5: Method Comparison (Popularity vs Weighted rating vs Collaborative Filtering)
@app.route("/compare")
def compare():
    user = pick_user()

    def with_titles(series):
        return [{"title": movies.set_index("movieId").loc[m, "title"], "value": round(float(v), 2)}
                for m, v in series.items()]

    pop = rec.popularity(user, 10, "count")
    wr = rec.popularity(user, 10, "wr")
    cf = rec.recommend_cf(user, 10)
    evaluation = json.loads(EVAL_PATH.read_text()) if EVAL_PATH.exists() else None
    overlap = {
        "pop_cf": len(set(pop.index) & set(cf["movieId"])) if len(cf) else 0,
        "wr_cf": len(set(wr.index) & set(cf["movieId"])) if len(cf) else 0,
        "pop_wr": len(set(pop.index) & set(wr.index)),
    }
    return render_template(
        "compare.html", user_ids=rec.users.tolist(), selected_user=user,
        pop=with_titles(pop), wr=with_titles(wr), cf=cf.to_dict("records"),
        overlap=overlap, ev=evaluation["summary"] if evaluation else None,
        cold=evaluation["cold_users_seed42"] if evaluation else None,
    )


# Module 6: Cold-Start Demonstration
@app.route("/cold-start", methods=["GET"])
def cold_start():
    chosen = request.args.getlist("genre")
    new_user = rec.recommend_genres(chosen, 10) if chosen else []

    # new user who also rated a few popular films (fold-in collaborative filtering)
    starter = rec.popularity(None, 8, "count", exclude_seen=False).index.tolist()
    starter_movies = movies.set_index("movieId").loc[starter, "title"].to_dict()
    given = {}
    for mid in starter:
        v = request.args.get(f"r{mid}", type=float)
        if v:
            given[mid] = v
    fold_in = rec.recommend_new_user(given, 10).to_dict("records") if given else []

    # new movie (no ratings): genre similarity
    movie_genres = request.args.getlist("mgenre")
    est, similar = rec.similar_by_genre(movie_genres, 8) if movie_genres else (None, [])
    return render_template(
        "cold_start.html", genres=ALL_GENRES, chosen=chosen, new_user=new_user,
        starter=starter_movies, given=given, fold_in=fold_in,
        movie_genres=movie_genres, estimate=est, similar=similar,
    )


# Module 7: Feedback Capture Mock-up (prototype: stored in memory only)
@app.route("/feedback", methods=["GET", "POST"])
def feedback():
    if request.method == "POST":
        FEEDBACK.append({
            "user": request.form.get("user_id", type=int),
            "movie": request.form.get("title", ""),
            "action": request.form.get("action", ""),
            "stars": request.form.get("stars", default=None, type=int),
        })
        return redirect(url_for("feedback", user_id=request.form.get("user_id", type=int)))
    user = pick_user()
    recs = rec.recommend_cf(user, 5)
    return render_template(
        "feedback.html", user_ids=rec.users.tolist(), selected_user=user,
        recs=recs.to_dict("records"), log=FEEDBACK[-10:][::-1], total=len(FEEDBACK),
    )


# Module 1: Dataset Explorer
@app.route("/explorer")
def explorer():
    q = request.args.get("q", "").strip()
    genre = request.args.get("genre", "")
    min_ratings = request.args.get("min_ratings", default=0, type=int)
    stats = ratings.groupby("movieId")["rating"].agg(total_ratings="count", average_rating="mean")
    df = movies.merge(stats, on="movieId", how="left").fillna({"total_ratings": 0})
    if q:
        df = df[df["title"].str.contains(q, case=False, regex=False)]
    if genre:
        df = df[df["genres"].str.split("|").apply(lambda g: genre in g)]
    df = df[df["total_ratings"] >= min_ratings]
    matched = len(df)
    df = df.sort_values("total_ratings", ascending=False).head(50)
    sparsity = 1 - len(ratings) / (ratings["userId"].nunique() * len(movies))
    return render_template(
        "explorer.html", genres=ALL_GENRES, q=q, genre=genre, min_ratings=min_ratings,
        matched=matched, rows=df.to_dict("records"),
        n_movies=len(movies), n_users=ratings["userId"].nunique(), n_ratings=len(ratings),
        sparsity=round(100 * sparsity, 1),
    )


# Popularity Analysis
@app.route("/popularity")
def popularity():
    popular_movies = ratings.groupby("movieId").agg(
        total_ratings=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()

    popular_movies = movies.merge(
        popular_movies, on="movieId"
    )

    popular_movies = popular_movies.sort_values(
        by="total_ratings", ascending=False
    ).head(20)

    return render_template(
        "popularity.html",
        movies=popular_movies.to_dict("records")
    )


# User Preferences
@app.route("/preferences")
def preferences():
    user_ids = sorted(ratings["userId"].unique().tolist())

    selected_user = request.args.get("user_id", default=None, type=int)

    if selected_user not in user_ids:
        if request.args.get("user_id"):
            g.warning = (f"User id '{request.args.get('user_id')}' was not found (valid ids are "
                         f"{user_ids[0]}-{user_ids[-1]}); showing user {user_ids[0]} instead.")
        selected_user = user_ids[0]

    user_data = ratings[
        ratings["userId"] == selected_user
    ].merge(movies, on="movieId")

    genre_data = user_data.assign(
        genres=user_data["genres"].str.split("|")
    ).explode("genres")

    min_count = request.args.get("min_count", default=3, type=int)
    genre_preferences = genre_data.groupby("genres").agg(
        average_rating=("rating", "mean"),
        movies_rated=("movieId", "nunique")
    ).reset_index()
    # a minimum number of ratings avoids "favourite genre = one 5-star rating"
    genre_preferences = genre_preferences[
        genre_preferences["movies_rated"] >= min_count
    ].sort_values("average_rating", ascending=False).head(10)

    user_movies = user_data.sort_values(
        "rating", ascending=False
    ).head(15)

    return render_template(
        "preferences.html",
        user_ids=user_ids,
        selected_user=selected_user,
        min_count=min_count,
        genre_preferences=genre_preferences.to_dict("records"),
        user_movies=user_movies.to_dict("records")
    )


# Rating Bias Analysis
@app.route("/bias")
def bias():
    overall_average = round(ratings["rating"].mean(), 2)

    rating_distribution = ratings.groupby("rating").size().reset_index(
        name="total"
    )

    user_bias = ratings.groupby("userId").agg(
        average_rating=("rating", "mean"),
        total_ratings=("rating", "count")
    ).reset_index()

    # Ignore users with fewer than 20 ratings
    user_bias = user_bias[user_bias["total_ratings"] >= 20].copy()

    user_bias["difference"] = (
        user_bias["average_rating"] - overall_average
    ).round(2)

    user_bias_high = user_bias.sort_values("difference", ascending=False).head(10)
    user_bias_low = user_bias.sort_values("difference", ascending=True).head(10)
    user_bias = pd.concat([user_bias_high, user_bias_low])

    return render_template(
        "bias.html",
        overall_average=overall_average,
        rating_distribution=rating_distribution.to_dict("records"),
        user_bias=user_bias.to_dict("records")
    )


# About Project
@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)  # local demonstration only
