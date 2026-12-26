import pandas as pd
import streamlit as st

from modules.csp_module import apply_constraints
from modules.decision_module import get_final_recommendations, minimax_recommend
from modules.explanation_module import generate_explanation
from modules.heuristic_module import compute_heuristic
from modules.ml_module import cluster_movies, predict_ratings
from modules.search_module import astar_search, bfs_search, build_movie_graph, dfs_search
from utils.data_loader import load_movies

st.set_page_config(page_title="AI Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_data
def films():
    return load_movies()


@st.cache_data(show_spinner="Ranking films...")
def recommend(genres, years, minutes, rating, count):
    wanted = {"genres": list(genres), "min_year": years[0], "max_year": years[1],
              "min_duration": minutes[0], "max_duration": minutes[1], "min_rating": rating}
    found, log = apply_constraints(films(), wanted)
    scored = compute_heuristic(found, list(genres))
    ranked = predict_ratings(cluster_movies(scored))
    return wanted, found, log, scored, ranked, get_final_recommendations(ranked, top_n=count)


genres = sorted(films()["genre"].unique())
st.title("What should you watch?")
st.write("Six AI techniques choose together, and every pick comes with a reason. "
         "The films are generated sample data, so you will not find these titles in a cinema.")
with st.sidebar:
    st.header("Your taste")
    liked = st.multiselect("Genres", genres, ["Action", "Sci-Fi"])
    years = st.slider("Years", 1990, 2024, (2000, 2024))
    minutes = st.slider("Length in minutes", 60, 200, (80, 160))
    rating = st.slider("Lowest rating", 1.0, 10.0, 5.0, 0.5)
    count = st.slider("How many films", 5, 20, 6)
if not liked:
    st.info("Choose at least one genre to begin.")
    st.stop()

wanted, found, log, scored, ranked, best = recommend(tuple(liked), years, minutes, rating, count)
picks, together, inside = st.tabs(["Your films", "Watch with a friend", "How it decided"])

with picks:
    if any("Relaxed" in line for line in log):
        st.warning("Nothing matched exactly, so some limits were loosened.")
    columns = st.columns(3)
    for i, (_, film) in enumerate(best.iterrows()):
        with columns[i % 3].container(border=True):
            st.subheader(film["title"])
            st.caption(f"{film['genre']} · {film['year']} · {film['duration_minutes']} min")
            st.metric("Rating", f"{film['rating']:.1f}")
            with st.expander("Why this one?"):
                st.write(generate_explanation(film, wanted))

with together:
    st.write("Two people, different tastes. Minimax picks the film with the best worst case, so nobody is stuck with a bad evening.")
    friend = st.selectbox("Your friend likes", genres, index=1)
    choice, steps = minimax_recommend(best.to_dict("records"), liked[0], friend)
    if choice:
        st.success(f"Watch **{choice['title']}** ({choice['genre']}, rated {choice['rating']})")
        with st.expander("See the reasoning"):
            st.code("\n".join(steps), language=None)
    else:
        st.info("Not enough films to compare. Loosen your limits a little.")

with inside:
    a, b, c = st.columns(3)
    a.metric("All films", len(films()))
    b.metric("Match your limits", len(found))
    c.metric("Recommended", len(best))
    st.subheader("Groups of similar films")
    st.scatter_chart(ranked.assign(group="Group " + (ranked["cluster"] + 1).astype(str)),
                     x="duration_minutes", y="rating", color="group", x_label="Length in minutes", y_label="Rating")
    st.subheader("Three ways to explore from the same film")
    graph, start = build_movie_graph(found), found["movie_id"].iloc[0]
    goals, titles = set(best["movie_id"]), found.set_index("movie_id")["title"]
    paths = {"Breadth-first": bfs_search(graph, start, goals), "Depth-first": dfs_search(graph, start, goals),
             "A*": astar_search(graph, start, dict(zip(scored["movie_id"], scored["heuristic_score"])))}
    st.dataframe(pd.DataFrame({k: pd.Series([titles.get(i, "") for i in v[:8]]) for k, v in paths.items()}).fillna(""), hide_index=True)
    with st.expander("Filtering steps"):
        st.code("\n".join(log), language=None)

st.caption("Built by Muhammad Suleman and Muhammad Sumair. [Code](https://github.com/sulemanliaqat17-maker/ai-movie-recommender)")
