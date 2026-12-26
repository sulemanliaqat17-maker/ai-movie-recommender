

import pandas as pd
import numpy as np


def compute_heuristic(df, preferred_genres):
    
    # Work on a copy to avoid modifying original
    result = df.copy()
    
    # --- Normalize votes to 0-1 range ---
    min_votes = result["votes"].min()
    max_votes = result["votes"].max()
    if max_votes > min_votes:
        result["normalized_votes"] = (result["votes"] - min_votes) / (max_votes - min_votes)
    else:
        result["normalized_votes"] = 0.5  # fallback if all votes are the same
    
    # --- Normalize year to 0-1 range (higher = more recent) ---
    min_year = result["year"].min()
    max_year = result["year"].max()
    if max_year > min_year:
        result["year_recency"] = (result["year"] - min_year) / (max_year - min_year)
    else:
        result["year_recency"] = 0.5  # fallback
    
    # --- Genre match: 1.0 if matches preference, 0.5 otherwise ---
    if preferred_genres:
        result["genre_match"] = result["genre"].apply(
            lambda g: 1.0 if g in preferred_genres else 0.5
        )
    else:
        result["genre_match"] = 0.5  # no preference = neutral
    
    # --- Compute heuristic score using weighted sum ---
    # Rating is already on 1-10 scale, we normalize it to 0-1 by dividing by 10
    result["heuristic_score"] = (
        (result["rating"] / 10.0) * 0.4 +
        result["normalized_votes"] * 0.3 +
        result["genre_match"] * 0.2 +
        result["year_recency"] * 0.1
    )
    
    # Round for readability
    result["heuristic_score"] = result["heuristic_score"].round(4)
    
    # Sort by heuristic score (best first)
    result = result.sort_values("heuristic_score", ascending=False).reset_index(drop=True)
    
    print(f"[Heuristic] Computed heuristic scores for {len(result)} movies")
    print(f"[Heuristic] Top score: {result['heuristic_score'].iloc[0]:.4f}, "
          f"Bottom score: {result['heuristic_score'].iloc[-1]:.4f}")
    
    return result


# Allow running this file directly for testing
if __name__ == "__main__":
    from utils.data_loader import load_movies
    
    df = load_movies()
    scored = compute_heuristic(df, ["Sci-Fi", "Action"])
    print("\nTop 10 movies by heuristic score:")
    print(scored[["title", "genre", "rating", "heuristic_score"]].head(10))
