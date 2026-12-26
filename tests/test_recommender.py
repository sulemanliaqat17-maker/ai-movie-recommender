import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from modules.csp_module import apply_constraints
from modules.decision_module import get_final_recommendations, minimax_recommend
from modules.heuristic_module import compute_heuristic
from modules.ml_module import cluster_movies, predict_ratings
from modules.search_module import bfs_search, build_movie_graph
from utils.data_loader import load_movies

PREFS = {"genres": ["Action", "Sci-Fi"], "min_year": 2000, "max_year": 2024,
         "min_duration": 80, "max_duration": 160, "min_rating": 5.0}


def test_constraints_are_respected():
    films, _ = apply_constraints(load_movies(), PREFS)
    assert len(films) > 0
    assert set(films["genre"]) <= {"Action", "Sci-Fi"}
    assert films["rating"].min() >= 5.0


def test_impossible_request_is_relaxed():
    films, log = apply_constraints(load_movies(), {**PREFS, "min_rating": 10.1})
    assert len(films) > 0
    assert any("Relaxed" in line for line in log)


def test_full_pipeline_ranks_films():
    df = predict_ratings(cluster_movies(compute_heuristic(load_movies(), ["Drama"])))
    top = get_final_recommendations(df, top_n=5)
    assert len(top) == 5
    assert top["final_score"].is_monotonic_decreasing
    assert df["cluster"].nunique() == 5


def test_minimax_takes_the_best_worst_case():
    films = [{"title": f"F{i}", "genre": "Drama", "rating": r}
             for i, r in enumerate([9, 9, 1, 6, 7, 8, 5, 5, 5])]
    best, _ = minimax_recommend(films, "Drama", "Drama")
    assert best["rating"] == 6


def test_search_starts_at_the_chosen_film():
    graph = build_movie_graph(load_movies())
    start = next(iter(graph))
    assert bfs_search(graph, start, [graph[start][0]])
