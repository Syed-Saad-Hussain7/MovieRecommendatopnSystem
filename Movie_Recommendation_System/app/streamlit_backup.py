
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

movies = pd.read_csv(BASE_DIR / "dataset" / "movies.csv")
ratings = pd.read_csv(BASE_DIR / "dataset" / "ratings.csv")

st.set_page_config(
    page_title="Movie Analytics | Group 6",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Theme
st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #E5E7EB;
}
[data-testid="stSidebar"] {
    background: #111827;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3 {
    color: #F8FAFC;
}
[data-testid="stMetric"] {
    background: #172033;
    border: 1px solid #26344D;
    padding: 20px;
    border-radius: 14px;
}
[data-testid="stMetricValue"] {
    color: #A78BFA;
}
.stSelectbox, .stButton {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🎬 MOVIE ANALYTICS")
st.sidebar.caption("Group 6 | Data Mining Project")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Movie Recommendations",
        "User Preferences",
        "Popularity Analysis",
        "Rating Bias Analysis",
        "About Project"
    ]
)

# Header
st.title("🎬 Movie Recommendation System")
st.caption("Movie Intelligence & User Preference Analytics")
st.divider()

if page == "Dashboard":

    st.subheader("Overview Dashboard")
    st.write("Welcome to your Movie Analytics Platform.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Movies", f"{movies['movieId'].nunique():,}")
    col2.metric("Total Users", f"{ratings['userId'].nunique():,}")
    col3.metric("Total Ratings", f"{len(ratings):,}")
    col4.metric("Average Rating", f"{ratings['rating'].mean():.2f} / 5")

    st.divider()
    st.subheader("⭐ Movie Rating Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        ratings["rating"],
        bins=10,
        edgecolor="white"
    )

    ax.set_xlabel("Movie Ratings")
    ax.set_ylabel("Number of Ratings")
    ax.set_title("Distribution of Movie Ratings")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("System Features")

    c1, c2 = st.columns(2)

    with c1:
        st.info("📊 Popularity-Based Recommendations")
        st.info("👥 Collaborative Filtering")

    with c2:
        st.info("🎭 User Genre Preferences")
        st.info("⭐ Rating Bias Analysis")

    st.success("Movie Analytics Dashboard is running!")

elif page == "Movie Recommendations":

    st.subheader("🎬 Personalized Movie Recommendations")

    user_ids = sorted(ratings["userId"].unique())

    selected_user = st.selectbox(
        "Select User ID",
        user_ids
    )
    user_item_matrix = ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating"
    ).fillna(0)

    user_similarity = cosine_similarity(user_item_matrix)

    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )
    similar_users = user_similarity_df[selected_user].drop(
        selected_user
    ).sort_values(ascending=False).head(10)

    st.subheader("👥 Similar Users")
    watched_movies = ratings[
        ratings["userId"] == selected_user
    ]["movieId"].tolist()

    weighted_scores = ratings[
        ratings["userId"].isin(similar_users.index)
    ].copy()

    weighted_scores["similarity"] = weighted_scores["userId"].map(
        similar_users
    )

    weighted_scores = weighted_scores[
        ~weighted_scores["movieId"].isin(watched_movies)
    ]

    weighted_scores["weighted_score"] = (
        weighted_scores["rating"] * weighted_scores["similarity"]
    )

    recommendations = weighted_scores.groupby("movieId").agg(
        total_score=("weighted_score", "sum"),
        total_similarity=("similarity", "sum")
    ).reset_index()

    recommendations["predicted_rating"] = (
        recommendations["total_score"] / recommendations["total_similarity"]
    )

    recommendations = recommendations.merge(
        movies,
        on="movieId"
    ).sort_values(
        "predicted_rating",
        ascending=False
    ).head(10)

    st.subheader("🎬 Collaborative Filtering Recommendations")

    st.dataframe(
        recommendations[
            ["title", "predicted_rating"]
        ],
        use_container_width=True
    )

    st.dataframe(
        similar_users.reset_index(),
        use_container_width=True
    )
    user_ratings = ratings[
        ratings["userId"] == selected_user
    ]

    watched_movies = user_ratings["movieId"].tolist()

    rated_movies = user_ratings.merge(
        movies,
        on="movieId"
    )

    rated_movies["genres"] = rated_movies["genres"].str.split("|")

    user_genres = rated_movies.explode("genres")

    genre_preferences = user_genres.groupby("genres")["rating"].mean().reset_index()

    genre_preferences = genre_preferences.rename(
        columns={"rating": "genre_score"}
    )

    candidates = movies[
        ~movies["movieId"].isin(watched_movies)
    ].copy()

    candidates["genres"] = candidates["genres"].str.split("|")

    candidates = candidates.explode("genres")

    candidates = candidates.merge(
        genre_preferences,
        on="genres",
        how="left"
    )

    recommendations = candidates.groupby(
        ["movieId", "title"]
    ).agg(
        genre_score=("genre_score", "mean")
    ).reset_index()

    recommendations = recommendations.dropna(
        subset=["genre_score"]
    )

    recommendations = recommendations.sort_values(
        "genre_score",
        ascending=False
    ).head(10)

    st.subheader("⭐ Recommended Movies For You")

    st.dataframe(
        recommendations,
        use_container_width=True
    )

    st.caption(
        "Recommendations are based on the user's preferred movie genres."
    )

elif page == "User Preferences":

    st.subheader("🎭 User Preferences")

    user_ids = sorted(ratings["userId"].unique())

    selected_user = st.selectbox(
        "Select User ID",
        user_ids
    )

    user_data = ratings[
        ratings["userId"] == selected_user
    ]

    user_movies = user_data.merge(
        movies,
        on="movieId"
    )

    user_movies["genres"] = user_movies["genres"].str.split("|")

    user_genres = user_movies.explode("genres")

    genre_counts = user_genres.groupby("genres").size().reset_index(name="total_movies")

    genre_counts = genre_counts.sort_values(
        "total_movies",
        ascending=False
    )

    st.subheader("Your Favourite Genres")

    st.dataframe(genre_counts, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        genre_counts["genres"],
        genre_counts["total_movies"]
    )

    ax.set_title("User Genre Preferences")
    ax.set_xlabel("Genres")
    ax.set_ylabel("Number of Movies")

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

elif page == "Popularity Analysis":
    st.subheader("📊 Popularity Analysis")
    st.write("Popularity page is working!")

    movie_stats = ratings.groupby("movieId").agg(
        total_ratings=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()

    movie_stats = movie_stats.merge(movies, on="movieId")

    top_movies = movie_stats.sort_values(
        by="total_ratings",
        ascending=False
    ).head(10)

    st.write("### Top 10 Most Popular Movies")

    st.dataframe(
        top_movies[["title", "total_ratings", "average_rating"]],
        use_container_width=True
    
    )
    st.caption("Movies are ranked by the total number of user ratings.")

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.barh(
        top_movies["title"],
        top_movies["total_ratings"]
    )

    ax.set_xlabel("Total Ratings")
    ax.set_title("Top 10 Popular Movies")
    ax.invert_yaxis()

    st.pyplot(fig)
    plt.close(fig)

elif page == "Rating Bias Analysis":

    st.subheader("⭐ Rating Bias Analysis")

    movie_stats = ratings.groupby("movieId").agg(
        total_ratings=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()

    movie_stats = movie_stats.merge(movies, on="movieId")

    C = ratings["rating"].mean()
    m = 50

    movie_stats["weighted_rating"] = (
        (movie_stats["total_ratings"] / (movie_stats["total_ratings"] + m))
        * movie_stats["average_rating"]
        +
        (m / (movie_stats["total_ratings"] + m))
        * C
    )

    reliable_movies = movie_stats[
        movie_stats["total_ratings"] >= m
    ]

    top_weighted = reliable_movies.sort_values(
        "weighted_rating",
        ascending=False
    ).head(10)

    st.write("### Top 10 Movies by Weighted Rating")

    st.dataframe(
        top_weighted[
            ["title", "total_ratings", "average_rating", "weighted_rating"]
        ],
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.barh(
        top_weighted["title"],
        top_weighted["weighted_rating"]
    )

    ax.set_xlabel("Weighted Rating")
    ax.set_title("Top 10 Reliable Movies")

    ax.invert_yaxis()

    st.pyplot(fig)
    plt.close(fig)

elif page == "About Project":

    st.subheader("🎬 About Our Project")

    st.title("Movie Recommendation, Rating Bias & User Preference Mining System")

    st.write("""
    This project analyzes movie ratings and user preferences
    to generate personalized movie recommendations.
    """)

    st.divider()

    st.subheader("📌 Project Information")

    st.write("**Group:** MASH")
    st.write("**Dataset:** MovieLens Latest Small")
    st.write("**Movies:**", len(movies))
    st.write("**Users:**", ratings["userId"].nunique())
    st.write("**Total Ratings:**", len(ratings))

    st.divider()

    st.subheader("⚙️ Techniques Used")

    st.markdown("""
    - Data Cleaning and Preprocessing
    - Exploratory Data Analysis
    - Popularity-Based Recommendation
    - Genre Preference Mining
    - Weighted Rating
    - Personalized Recommendations
    - Data Visualization
    """)

    st.divider()

    st.subheader("💻 Technologies")

    st.write("Python | Pandas | NumPy | Matplotlib | Streamlit")

    st.success("MASH - Data Mining Project")