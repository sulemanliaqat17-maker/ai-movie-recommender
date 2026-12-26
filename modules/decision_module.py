

import pandas as pd
import numpy as np


def get_final_recommendations(df, top_n=10):
    
    result = df.copy()
    
    # Make sure required columns exist
    if "heuristic_score" not in result.columns:
        print("[Decision] Warning: heuristic_score not found. Using rating/10 as fallback.")
        result["heuristic_score"] = result["rating"] / 10.0
    
    if "predicted_rating" not in result.columns:
        print("[Decision] Warning: predicted_rating not found. Using rating as fallback.")
        result["predicted_rating"] = result["rating"]
    
    # Compute final score
    result["final_score"] = (
        result["heuristic_score"] * 0.6 + 
        result["predicted_rating"] / 10.0 * 0.4
    )
    
    # Round for readability
    result["final_score"] = result["final_score"].round(4)
    
    # Sort by final score and return top N
    result = result.sort_values("final_score", ascending=False).reset_index(drop=True)
    top_movies = result.head(top_n)
    
    print(f"[Decision] Top {top_n} recommendations selected.")
    print(f"[Decision] Best score: {top_movies['final_score'].iloc[0]:.4f}")
    
    return top_movies


def _compute_movie_score(movie, user_genre):
    
    # Genre match gives a big bonus
    genre_bonus = 3.0 if movie["genre"] == user_genre else 0.0
    # Combine with rating
    score = movie["rating"] / 10.0 + genre_bonus
    return round(score, 2)


def minimax_recommend(movies_list, user1_genre, user2_genre):
    
    tree_log = []
    
    # We need at least 9 movies to build a 3x3 tree
    if len(movies_list) < 9:
        # Pad with duplicates if not enough
        while len(movies_list) < 9:
            movies_list.append(movies_list[0])
    
    # Take first 9 movies and arrange into 3 branches, each with 3 leaves
    branches = [
        movies_list[0:3],   # Branch 0
        movies_list[3:6],   # Branch 1
        movies_list[6:9],   # Branch 2
    ]
    
    tree_log.append("=== Minimax Game Tree ===")
    tree_log.append(f"User 1 prefers: {user1_genre} (MAX player)")
    tree_log.append(f"User 2 prefers: {user2_genre} (MIN player)")
    tree_log.append("")
    
    # For each branch, MIN player (User 2) picks the leaf that minimizes User 1's score
    branch_values = []
    branch_movies = []
    
    for i, branch in enumerate(branches):
        tree_log.append(f"Branch {i + 1}:")
        
        # Compute scores for each leaf (movie) from User 1's perspective
        leaf_scores = []
        for movie in branch:
            # Score combines both users' preferences
            u1_score = _compute_movie_score(movie, user1_genre)
            u2_score = _compute_movie_score(movie, user2_genre)
            # Combined: average of both (compromise)
            combined = round((u1_score + u2_score) / 2, 2)
            leaf_scores.append(combined)
            tree_log.append(f"  Leaf: {movie['title']} | U1={u1_score}, U2={u2_score}, Combined={combined}")
        
        # MIN player picks the minimum value in this branch
        min_idx = leaf_scores.index(min(leaf_scores))
        min_value = leaf_scores[min_idx]
        min_movie = branch[min_idx]
        
        branch_values.append(min_value)
        branch_movies.append(min_movie)
        tree_log.append(f"  MIN picks: {min_movie['title']} (score={min_value})")
        tree_log.append("")
    
    # MAX player (User 1) picks the branch with the maximum value
    max_idx = branch_values.index(max(branch_values))
    best_movie = branch_movies[max_idx]
    best_value = branch_values[max_idx]
    
    tree_log.append(f"MAX picks Branch {max_idx + 1}: {best_movie['title']} (score={best_value})")
    tree_log.append(f"\n🎬 Compromise recommendation: {best_movie['title']}")
    
    print(f"[Decision] Minimax compromise: {best_movie['title']} (score={best_value})")
    
    return best_movie, tree_log


# Allow running this file directly for testing
if __name__ == "__main__":
    # Simple test
    test_movies = [
        {"title": f"Movie {i}", "genre": g, "rating": r}
        for i, (g, r) in enumerate([
            ("Action", 8.0), ("Comedy", 7.5), ("Action", 6.0),
            ("Drama", 9.0), ("Comedy", 8.5), ("Action", 7.0),
            ("Comedy", 6.5), ("Drama", 7.0), ("Action", 9.5),
        ])
    ]
    
    best, log = minimax_recommend(test_movies, "Action", "Comedy")
    print("\n".join(log))
