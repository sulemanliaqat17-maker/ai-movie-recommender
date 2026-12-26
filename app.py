import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import load_movies
from modules.csp_module import apply_constraints
from modules.search_module import build_movie_graph, bfs_search, dfs_search, astar_search
from modules.heuristic_module import compute_heuristic
from modules.ml_module import cluster_movies, predict_ratings
from modules.decision_module import get_final_recommendations, minimax_recommend
from modules.explanation_module import generate_explanation

st.set_page_config(
    page_title="Movie Recommendation System",
    layout="wide"
)

st.title("Hybrid AI Movie Recommendation System")
st.write("A university AI lab project combining CSP, Search, Heuristics, ML, and Decision Theory.")
st.markdown("---")

@st.cache_data
def get_movie_data():
    return load_movies()

df_original = get_movie_data()
all_genres = sorted(df_original["genre"].unique().tolist())

st.sidebar.header("Movie Recommender")

selected_genres = st.sidebar.multiselect(
    "Preferred Genres",
    options=all_genres,
    default=["Action", "Sci-Fi"]
)

year_range = st.sidebar.slider(
    "Year Range",
    min_value=1990,
    max_value=2024,
    value=(2000, 2024)
)

duration_range = st.sidebar.slider(
    "Duration Range (minutes)",
    min_value=60,
    max_value=200,
    value=(80, 160)
)

min_rating = st.sidebar.slider(
    "Minimum Rating",
    min_value=1.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

top_n = st.sidebar.number_input(
    "Top N Recommendations",
    min_value=5,
    max_value=20,
    value=10
)

st.sidebar.markdown("---")
multi_user = st.sidebar.checkbox("Enable Multi-User Mode (Minimax)", value=False)

user2_genre = None
if multi_user:
    user2_genre = st.sidebar.selectbox(
        "User 2's Preferred Genre",
        options=all_genres,
        index=1
    )

st.sidebar.markdown("---")
recommend_button = st.sidebar.button("Get Recommendations", use_container_width=True)

if recommend_button:
    user_preferences = {
        "genres": selected_genres,
        "min_year": year_range[0],
        "max_year": year_range[1],
        "min_duration": duration_range[0],
        "max_duration": duration_range[1],
        "min_rating": min_rating
    }

    with st.spinner("Applying CSP constraints..."):
        filtered_df, csp_log = apply_constraints(df_original, user_preferences)

    with st.spinner("Computing heuristic scores..."):
        scored_df = compute_heuristic(filtered_df, selected_genres)

    with st.spinner("Running ML models (K-Means + ANN)..."):
        clustered_df = cluster_movies(scored_df)
        predicted_df = predict_ratings(clustered_df)

    with st.spinner("Computing final recommendations..."):
        recommendations = get_final_recommendations(predicted_df, top_n=top_n)

    with st.spinner("Running search algorithms..."):
        graph = build_movie_graph(filtered_df)

        if len(filtered_df) > 0:
            seed_id = filtered_df["movie_id"].iloc[0]
            goal_ids = set(recommendations["movie_id"].tolist())

            h_scores = dict(zip(
                scored_df["movie_id"],
                scored_df["heuristic_score"]
            ))

            bfs_result = bfs_search(graph, seed_id, goal_ids)
            dfs_result = dfs_search(graph, seed_id, goal_ids)
            astar_result = astar_search(graph, seed_id, h_scores)
        else:
            bfs_result, dfs_result, astar_result = [], [], []

    minimax_movie = None
    minimax_log = []
    if multi_user and user2_genre:
        with st.spinner("Running Minimax for multi-user decision..."):
            movies_for_minimax = recommendations.to_dict("records")
            user1_genre_for_mm = selected_genres[0] if selected_genres else "Action"
            minimax_movie, minimax_log = minimax_recommend(
                movies_for_minimax, user1_genre_for_mm, user2_genre
            )

    explanations = []
    for _, row in recommendations.iterrows():
        exp = generate_explanation(row, user_preferences)
        explanations.append(exp)

    tab_names = ["Recommendations", "Search", "ML", "CSP"]
    if multi_user:
        tab_names.append("Minimax")

    tabs = st.tabs(tab_names)

    # --- Recommendations tab ---
    with tabs[0]:
        st.header("Top Recommendations")
        st.write(f"Showing top {len(recommendations)} movies based on your preferences.")

        display_df = recommendations[["title", "genre", "year", "duration_minutes", "rating"]].copy()
        display_df.index = range(1, len(display_df) + 1)
        display_df.index.name = "Rank"

        if "predicted_rating" in recommendations.columns:
            display_df["predicted_rating"] = recommendations["predicted_rating"].values
        if "final_score" in recommendations.columns:
            display_df["final_score"] = recommendations["final_score"].round(4).values
        if "cluster" in recommendations.columns:
            display_df["cluster"] = recommendations["cluster"].values

        st.dataframe(display_df, use_container_width=True)

        st.subheader("Explanations")
        for idx, (_, movie) in enumerate(recommendations.iterrows()):
            if idx < len(explanations):
                with st.expander(f"{movie['title']} - Why recommended?"):
                    st.write(explanations[idx])

    # --- Search tab ---
    with tabs[1]:
        st.header("Search Algorithm Results")
        st.write("Comparison of BFS, DFS, and A* search on the movie graph.")

        st.subheader("A* Exploration Order (first 20)")
        if astar_result:
            astar_display = astar_result[:20]
            for i, mid in enumerate(astar_display):
                movie_row = filtered_df[filtered_df["movie_id"] == mid]
                if len(movie_row) > 0:
                    title = movie_row["title"].iloc[0]
                    score = h_scores.get(mid, 0)
                    st.text(f"  {i + 1}. Movie #{mid}: {title} (h={score:.4f})")

        st.markdown("---")

        st.subheader("Search Comparison (first 10 explored)")
        max_show = min(10, len(bfs_result), len(dfs_result), len(astar_result))

        if max_show > 0:
            comparison_data = {
                "Step": list(range(1, max_show + 1)),
                "BFS (Movie ID)": bfs_result[:max_show],
                "DFS (Movie ID)": dfs_result[:max_show],
                "A* (Movie ID)": astar_result[:max_show]
            }
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

            col1, col2, col3 = st.columns(3)
            col1.metric("BFS Total Explored", len(bfs_result))
            col2.metric("DFS Total Explored", len(dfs_result))
            col3.metric("A* Total Explored", len(astar_result))
        else:
            st.warning("Not enough data to compare search algorithms.")

    # --- ML tab ---
    with tabs[2]:
        st.header("Machine Learning Insights")

        st.subheader("K-Means Clustering (Rating vs Duration)")
        st.write("Movies grouped into 5 clusters based on genre, rating, duration, and year.")

        fig1, ax1 = plt.subplots(figsize=(10, 6))
        scatter = ax1.scatter(
            predicted_df["duration_minutes"],
            predicted_df["rating"],
            c=predicted_df["cluster"],
            cmap="tab10",
            alpha=0.7,
            s=40
        )
        ax1.set_xlabel("Duration (minutes)")
        ax1.set_ylabel("Rating")
        ax1.set_title("Movie Clusters")
        plt.colorbar(scatter, ax=ax1, label="Cluster")
        st.pyplot(fig1)
        plt.close(fig1)

        st.markdown("---")

        st.subheader("Predicted vs Actual Rating (Top Movies)")
        top_for_chart = recommendations.head(min(10, len(recommendations)))

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        x_pos = np.arange(len(top_for_chart))
        bar_width = 0.35

        ax2.bar(x_pos - bar_width / 2, top_for_chart["rating"], bar_width, label="Actual Rating", color="steelblue")
        ax2.bar(x_pos + bar_width / 2, top_for_chart["predicted_rating"], bar_width, label="Predicted Rating", color="coral")

        short_titles = [t[:15] + "..." if len(t) > 15 else t for t in top_for_chart["title"]]
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(short_titles, rotation=45, ha="right", fontsize=9)
        ax2.set_ylabel("Rating")
        ax2.set_title("Actual vs Predicted Rating")
        ax2.legend()
        ax2.set_ylim(0, 11)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

        st.markdown("---")
        st.subheader("Cluster Distribution")
        cluster_counts = predicted_df["cluster"].value_counts().sort_index()
        st.bar_chart(cluster_counts)

    # --- CSP tab ---
    with tabs[3]:
        st.header("CSP Constraint Filtering Log")
        st.write("Step-by-step log of how constraints were applied to filter movies.")

        for i, line in enumerate(csp_log):
            if "Starting" in line:
                st.info(line)
            elif "No movies" in line or "Relaxed" in line:
                st.warning(line)
            elif "Final" in line:
                st.success(line)
            else:
                st.text(f"  Step {i}: {line}")

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Original Movies", len(df_original))
        col2.metric("After Filtering", len(filtered_df))
        col3.metric("Recommended", len(recommendations))

    # --- Minimax tab (only if multi-user enabled) ---
    if multi_user and len(tabs) > 4:
        with tabs[4]:
            st.header("Minimax Multi-User Decision")
            st.write("Finding a compromise movie for two users with different preferences.")

            if minimax_movie:
                st.subheader("Game Tree Log")
                st.code("\n".join(minimax_log), language="text")

                st.markdown("---")
                st.subheader("Compromise Movie Selected")
                st.write(f"**Title:** {minimax_movie['title']}")
                st.write(f"**Genre:** {minimax_movie['genre']} | **Rating:** {minimax_movie['rating']}/10")
                st.write(f"This movie was selected as the best compromise between "
                         f"User 1 ({selected_genres[0] if selected_genres else 'N/A'}) and User 2 ({user2_genre}).")
            else:
                st.warning("Could not run Minimax. Make sure you have enough filtered movies.")

    st.sidebar.success(f"Done! Found {len(recommendations)} recommendations.")

else:
    st.write("Use the sidebar on the left to set your movie preferences, then click "
             "**Get Recommendations** to see AI-powered movie suggestions.")
    st.write("")
    st.write("This system uses multiple AI techniques:")
    st.write("- **CSP** to filter movies by your preferences")
    st.write("- **Search Algorithms (BFS, DFS, A*)** to explore the movie graph")
    st.write("- **Heuristic Ranking** to score movies")
    st.write("- **K-Means Clustering** to group similar movies")
    st.write("- **Neural Network (ANN)** to predict movie ratings")
    st.write("- **Minimax** for multi-user compromise decisions")
    st.write("- **Explainable AI** to explain recommendations")

    st.markdown("---")
    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(10), use_container_width=True, hide_index=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Movies", len(df_original))
    col2.metric("Genres", df_original["genre"].nunique())
    col3.metric("Year Range", f"{df_original['year'].min()}-{df_original['year'].max()}")
    col4.metric("Avg Rating", f"{df_original['rating'].mean():.1f}")
