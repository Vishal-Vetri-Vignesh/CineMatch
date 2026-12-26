
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
from urllib.parse import quote
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

    .main {
        background-color: #0E1117;
    }

    h1 {
        color: #FF4B4B;
        font-weight: 800;
    }

    h2, h3 {
        color: #FAFAFA;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
        padding: 10px;
        border-color: #333333;
    }

    section[data-testid="stSidebar"] {
        background-color: #161B22;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }

</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_movie_poster(title):
    try:
        movie_title = title.rsplit(" (", 1)[0]

        url = "https://www.omdbapi.com/"

        params = {
            "apikey": st.secrets["OMDB_API_KEY"],
            "t": movie_title
        }

        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        poster = data.get("Poster")

        if poster and poster != "N/A":
            return poster

        return None

    except Exception:
        return None

    
def display_movie_cards(movie_data, details=None, columns=3):

    if movie_data.empty:
        st.warning("No movies to display.")
        return

    for start in range(0, len(movie_data), columns):

        movie_batch = movie_data.iloc[start:start + columns]

        cols = st.columns(columns)

        for col, (_, movie) in zip(cols, movie_batch.iterrows()):

            with col:

                with st.container(border=True):

                    poster_url = get_movie_poster(movie["title"])

                    if poster_url:
                        st.image(
                            poster_url,
                            use_container_width=True
                        )
                    else:
                        st.info("Poster unavailable")

                    st.markdown(f"**{movie['title']}**")

                    if details:
                        for column, label in details.items():

                            if column in movie_data.columns:
                                value = movie[column]

                                if pd.notna(value):
                                    if isinstance(value, (int, float, np.number)):
                                        st.caption(f"{label}: {value:.2f}")
                                    else:
                                        st.caption(f"{label}: {value}")


# ==========================================
# 2. SIDEBAR NAVIGATION
# ==========================================


with st.sidebar:

    st.title("🎬 CineMatch")

    st.caption("Your Personal Movie Discovery Platform")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select a page",
        [
            "Home",
            "Explore Movies",
            "Similar Movies",
            "Personalized Recommendations",
            "Hybrid Recommendations",
            "New User Recommendations"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("🤖 Powered by Machine Learning")
    st.caption("CineMatch | Movie Recommendation System")


# ==========================================
# 3. LOAD DATASETS
# ==========================================

@st.cache_data
def load_data():

    movies = pd.read_csv("data/movies.csv")
    movie_features = pd.read_csv("data/movie_features.csv")
    ratings = pd.read_csv("data/ratings.csv")

    return movies, movie_features, ratings


# ==========================================
# 4. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    svd_model = joblib.load("models/svd_model.pkl")

    similarity_matrix = joblib.load(
        "models/similarity_matrix.pkl"
    )
    enhanced_similarity_matrix = joblib.load(
    "models/enhanced_similarity_matrix.pkl"
    )
    return svd_model, similarity_matrix,enhanced_similarity_matrix


movies, movie_features, ratings = load_data()
st.write("Movie dataset columns:", movies.columns.tolist())

svd_model, similarity_matrix, enhanced_similarity_matrix = load_models()

# ==========================================
# 5. GENRE FEATURES
# ==========================================

genre_columns = [
    "Action", "Adventure", "Animation", "Children",
    "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western"
]


movie_id_to_index = pd.Series(
    range(len(movie_features)),
    index=movie_features["movie_id"]
)


# ==========================================
# 6. CONTENT-BASED RECOMMENDATION
# ==========================================

def recommend_similar_movies(movie_title, n=5):

    movie_row = movie_features[
        movie_features["title"] == movie_title
    ]

    if movie_row.empty:
        return pd.DataFrame()

    movie_id = movie_row.iloc[0]["movie_id"]

    movie_index = movie_id_to_index.loc[movie_id]

    similarity_scores = list(
        enumerate(enhanced_similarity_matrix[movie_index])
    )

    similarity_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != movie_index
    ][:n]

    recommended_indices = [
        item[0] for item in similarity_scores
    ]

    results = movie_features.iloc[
        recommended_indices
    ][["title"]].copy()

    results["similarity_score"] = [
        enhanced_similarity_matrix[movie_index][i]
        for i in recommended_indices
    ]

    return results


# ==========================================
# 7. COLLABORATIVE FILTERING
# ==========================================

def collaborative_recommendations(user_id, n=10):

    rated_movies = ratings[
        ratings["user_id"] == user_id
    ]["movie_id"].tolist()

    all_movies = movies["movie_id"].tolist()

    unrated_movies = [
        movie_id for movie_id in all_movies
        if movie_id not in rated_movies
    ]

    predictions = []

    for movie_id in unrated_movies:

        prediction = svd_model.predict(
            user_id,
            movie_id
        )

        predictions.append(
            (movie_id, prediction.est)
        )

    predictions.sort(
        key=lambda x: x[1],
        reverse=True
    )

    top_predictions = predictions[:n]

    recommendations = pd.DataFrame(
        top_predictions,
        columns=["movie_id", "predicted_rating"]
    )

    recommendations = recommendations.merge(
        movies[["movie_id", "title"]],
        on="movie_id",
        how="left"
    )

    return recommendations[
        ["title", "predicted_rating"]
    ]


# ==========================================
# 8. HYBRID RECOMMENDATION SYSTEM
# ==========================================

def hybrid_recommendations(user_id, n=10):

    user_history = ratings[
        ratings["user_id"] == user_id
    ]

    if user_history.empty:
        return pd.DataFrame()

    liked_movies = user_history[
        user_history["rating"] >= 4
    ]

    if liked_movies.empty:
        return pd.DataFrame()

    genre_matrix = movie_features[
        genre_columns
    ].to_numpy()

    liked_indices = movie_id_to_index.loc[
        liked_movies["movie_id"]
    ].to_numpy()

    weights = liked_movies["rating"].to_numpy() - 3

    user_profile = np.average(
        genre_matrix[liked_indices],
        axis=0,
        weights=weights
    )

    content_scores = cosine_similarity(
        user_profile.reshape(1, -1),
        genre_matrix
    )[0]

    rated_movies = user_history[
        "movie_id"
    ].tolist()

    unrated_movies = movies[
        ~movies["movie_id"].isin(rated_movies)
    ].copy()

    predictions = []

    for movie_id in unrated_movies["movie_id"]:

        prediction = svd_model.predict(
            user_id,
            movie_id
        )

        predictions.append(
            (movie_id, prediction.est)
        )

    collaborative_scores = pd.DataFrame(
        predictions,
        columns=["movie_id", "predicted_rating"]
    )

    unrated_movies["content_score"] = [
        content_scores[
            movie_id_to_index.loc[movie_id]
        ]
        for movie_id in unrated_movies["movie_id"]
    ]

    recommendations = unrated_movies[
        ["movie_id", "title", "content_score"]
    ].merge(
        collaborative_scores,
        on="movie_id"
    )

    recommendations["cf_score"] = (
        recommendations["predicted_rating"] - 1
    ) / 4

    recommendations["hybrid_score"] = (
        0.7 * recommendations["cf_score"]
        + 0.3 * recommendations["content_score"]
    )

    recommendations = recommendations.sort_values(
        by="hybrid_score",
        ascending=False
    )

    return recommendations[
        [
            "title",
            "predicted_rating",
            "content_score",
            "hybrid_score"
        ]
    ].head(n)


# ==========================================
# 9. POPULAR MOVIE RECOMMENDATIONS
# ==========================================

def popular_recommendations(n=10):

    movie_stats = ratings.groupby("movie_id").agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()

    movie_stats = movie_stats.merge(
        movies[["movie_id", "title"]],
        on="movie_id",
        how="inner"
    )

    popular_movies = movie_stats[
        movie_stats["rating_count"] >= 50
    ].copy()

    popular_movies = popular_movies.sort_values(
        by="average_rating",
        ascending=False
    )

    return popular_movies[
        ["title", "rating_count", "average_rating"]
    ].head(n)


# ==========================================
# 10. HOME PAGE
# ==========================================

if page == "Home":

    st.title("🎬 CineMatch")

    st.subheader(
        "Your Personal Movie Recommendation Engine"
    )

    st.markdown("""
    Discover your next favourite movie using
    Machine Learning-powered recommendations.

    **Explore movies | Personalized picks | Hybrid AI**
    """)

    st.divider()


    st.header("Welcome to CineMatch! 👋")

    st.write("""
    Your intelligent movie discovery platform.
    Explore movies, find similar titles, and get recommendations
    based on your interests.
    """)

    st.subheader("🤖 Our Recommendation Techniques")
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("🎯 **Content-Based Filtering**\n\nFinds movies similar to your selected movie.")

        st.info("👥 **Collaborative Filtering**\n\nRecommends movies based on user ratings.")

    with col2:
        st.info("🧠 **Hybrid Recommendation**\n\nCombines content-based and collaborative filtering.")

        st.info("🔥 **Popular Movies**\n\nHelps new users discover popular movies.")
        
    st.divider()

    st.success("CineMatch is ready. Start exploring!")




# ==========================================
# 11. EXPLORE MOVIES PAGE
# ==========================================

elif page == "Explore Movies":

    
    st.title("🎥 Explore Movies")

    st.write(
        f"Total movies available: {len(movies)}"
    )

    search_movie = st.text_input(
        "Search for a movie",
        placeholder="Enter a movie title..."
    )

    if search_movie:

        filtered_movies = movies[
            movies["title"].str.contains(
                search_movie,
                case=False,
                na=False
            )
        ]

        st.write("Search Results")

        display_movies = filtered_movies.head(20)

    else:

        st.write(
            "Here are some movies from our dataset:"
        )

        display_movies = movies.head(10)

    if display_movies.empty:

        st.warning("No movies found. Try another title.")

    else:

        for start in range(0, len(display_movies), 3):

            movie_batch = display_movies.iloc[start:start+3]

            cols = st.columns(3)

            for col, (_, movie) in zip(cols, movie_batch.iterrows()):

                with col:

                    poster_url = get_movie_poster(movie["title"])

                    if poster_url:
                        st.image(poster_url, use_container_width=True)
                    else:
                        st.info("Poster unavailable")

                    st.markdown(f"**{movie['title']}**")

                    st.caption(
                        f"Movie ID: {movie['movie_id']}"
                    )



# ==========================================
# 12. SIMILAR MOVIES PAGE
# ==========================================

elif page == "Similar Movies":

    
    st.title("🎯 Similar Movie Recommendations")

    selected_movie = st.selectbox(
        "Choose a movie",
        movies["title"].tolist()
    )

    if st.button("Find Similar Movies"):

        recommendations = recommend_similar_movies(
            selected_movie,
            n=5
        )

        if not recommendations.empty:

            st.subheader(
                f"Movies similar to {selected_movie}"
            )

            display_movie_cards(
                recommendations,
                details={
                    "similarity_score": "Similarity"
                },
                columns=3
            )

        else:

            st.warning("No recommendations found.")



# ==========================================
# 13. PERSONALIZED RECOMMENDATIONS PAGE
# ==========================================

elif page == "Personalized Recommendations":

    
    st.title("👤 Personalized Recommendations")

    user_id = st.number_input(
        "Enter your User ID",
        min_value=1,
        max_value=943,
        value=196,
        step=1
    )

    if st.button("Get Personalized Recommendations"):

        recommendations = collaborative_recommendations(
            int(user_id),
            n=10
        )

        if recommendations.empty:

            st.warning("No recommendations found for this user.")

        else:

            st.subheader(
                f"Recommendations for User {int(user_id)}"
            )

            cols = st.columns(5)

            for i, (_, movie) in enumerate(recommendations.iterrows()):

                with cols[i % 5]:

                    poster_url = get_movie_poster(movie["title"])

                    if poster_url:
                        st.image(
                            poster_url,
                            use_container_width=True
                        )
                    else:
                        st.info("Poster unavailable")

                    st.markdown(f"**{movie['title']}**")

                    if "predicted_rating" in recommendations.columns:
                        st.caption(
                            f"⭐ Predicted Rating: {movie['predicted_rating']:.2f}"
                        )



# ==========================================
# 14. HYBRID RECOMMENDATIONS PAGE
# ==========================================

elif page == "Hybrid Recommendations":

    st.title("⭐ Hybrid Movie Recommendations")

    hybrid_user_id = st.number_input(
        "Enter User ID for Hybrid Recommendations",
        min_value=1,
        max_value=943,
        value=196,
        step=1
    )

    if st.button("Get Hybrid Recommendations"):

        recommendations = hybrid_recommendations(
            int(hybrid_user_id),
            n=10
        )

        if not recommendations.empty:

            st.subheader(
                f"Hybrid Recommendations for User {int(hybrid_user_id)}"
            )
            for start in range(0, len(recommendations), 3):
                movie_batch = recommendations.iloc[start:start+3]

                cols = st.columns(3)
                for col, (_, movie) in zip(cols, movie_batch.iterrows()):

                    with col:
                        poster_url = get_movie_poster(movie["title"])

                        if poster_url:
                            st.image(
                                poster_url,
                                use_container_width=True
                            )
                        else:
                            st.info("Poster unavailable")

                        st.markdown(f"**{movie['title']}**")

                        if "predicted_rating" in recommendations.columns:
                            st.caption(
                                f"Predicted Rating: {movie['predicted_rating']:.2f} ⭐"
                            )

        else:
            st.warning(
                "No recommendations available. "
                "This user may not have enough rating history."
            )

# ==========================================
# 15. NEW USER RECOMMENDATIONS PAGE
# ==========================================

elif page == "New User Recommendations":

    st.title("🆕 Discover Movies with CineMatch")

    user_type = st.radio(
        "Choose your user type",
        ["New User", "Existing User"],
        horizontal=True
    )


    if user_type == "New User":

        st.info(
            "New to CineMatch? Explore popular movies "
            "recommended by our system!"
        )

        if st.button("Explore Popular Movies"):

            recommendations = popular_recommendations(10)
            
            if not recommendations.empty:
                
                st.subheader("🔥 Popular Movies")

                cols = st.columns(3)

                for i, (_, movie) in enumerate(recommendations.iterrows()):
                    
                    with cols[i % 3]:

                        poster_url = get_movie_poster(movie["title"])

                        if poster_url:
                           st.image(
                                poster_url,
                                use_container_width=True
                            )
                        else:
                             st.info("Poster unavailable")

                        st.markdown(f"**{movie['title']}**")

                        if "average_rating" in recommendations.columns:
                            st.caption(
                                f"⭐ Average Rating: {movie['average_rating']:.2f}"
                            )

            else:
                st.warning("No popular movies found.")

    else:

        st.info(
            "Already using CineMatch? Enter your User ID "
            "to receive personalized hybrid recommendations."
        )

        existing_user_id = st.number_input(
            "Enter your User ID",
            min_value=1,
            max_value=943,
            value=196,
            step=1
        )

        if st.button("🎯 Get My Recommendations"):
            recommendations = hybrid_recommendations(
                int(existing_user_id),
                n=10
            )

            if not recommendations.empty:
                st.subheader("🎬 Recommended for You")

                cols = st.columns(3)

                for i, (_, movie) in enumerate(recommendations.iterrows()):
                     with cols[i % 3]:

                        poster_url = get_movie_poster(movie["title"])

                        if poster_url:
                            st.image(
                                poster_url,
                                use_container_width=True
                            )
                        else:
                            st.info("Poster unavailable")

                        st.markdown(f"**{movie['title']}**")

                        if "predicted_rating" in recommendations.columns:
                            st.caption(
                              f"⭐ Predicted Rating: {movie['predicted_rating']:.2f}"
                            )

            else:

                st.warning(
                    "Not enough rating history. "
                    "Try exploring popular movies."
                )  

            