"""Data-quality audit of the MovieLens Latest Small files (run from the project root).
Prints the checks reported in Section 4 of the proposal so they can be reproduced."""
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parent.parent / "dataset"
movies, ratings = pd.read_csv(D / "movies.csv"), pd.read_csv(D / "ratings.csv")
tags, links = pd.read_csv(D / "tags.csv"), pd.read_csv(D / "links.csv")

print("shapes:", movies.shape, ratings.shape, tags.shape, links.shape)
print("missing values:", {n: int(df.isna().sum().sum()) for n, df in
                           [("movies", movies), ("ratings", ratings), ("tags", tags), ("links", links)]})
print("duplicate (user, movie) pairs:", int(ratings.duplicated(["userId", "movieId"]).sum()))
print("duplicate titles:", int(movies["title"].duplicated().sum()))
print("rating values:", sorted(ratings["rating"].unique()))
print("rated movies:", ratings["movieId"].nunique(), "| movies without ratings:",
      len(movies) - ratings["movieId"].nunique())
print("tagged movieIds missing from movies:", int((~tags["movieId"].isin(movies["movieId"])).sum()))
per_user, per_movie = ratings.groupby("userId").size(), ratings.groupby("movieId").size()
print("ratings per user: min", per_user.min(), "median", per_user.median(), "max", per_user.max(),
      "| top-10 users share", round(per_user.nlargest(10).sum() / len(ratings), 3))
print("ratings per movie: median", per_movie.median(), "max", per_movie.max(),
      "| movies with one rating", int((per_movie == 1).sum()))
um = ratings.groupby("userId")["rating"].mean()
print("user mean rating: min", round(um.min(), 3), "max", round(um.max(), 3))
print("share of ratings >= 4.0:", round((ratings["rating"] >= 4).mean(), 4))
print("sparsity:", round(1 - len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique()), 4))
print("top-10 movies' share of ratings:", round(per_movie.nlargest(10).sum() / len(ratings), 4))
print("titles without a year:", int((~movies["title"].str.contains(r"\(\d{4}\)", regex=True)).sum()))
