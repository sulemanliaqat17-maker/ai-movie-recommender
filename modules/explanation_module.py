


def generate_explanation(movie_row, user_preferences):
    
    # Extract movie details
    title = movie_row.get("title", "Unknown")
    genre = movie_row.get("genre", "Unknown")
    rating = movie_row.get("rating", 0)
    year = movie_row.get("year", 0)
    heuristic = movie_row.get("heuristic_score", 0)
    final = movie_row.get("final_score", 0)
    predicted = movie_row.get("predicted_rating", 0)
    
    # Extract user preferences
    preferred_genres = user_preferences.get("genres", [])
    min_year = user_preferences.get("min_year", 1990)
    max_year = user_preferences.get("max_year", 2024)
    
    # Build explanation parts
    reasons = []
    
    # Check genre match
    if genre in preferred_genres:
        reasons.append(f"it matches your preferred genre ({genre})")
    else:
        reasons.append(f"its genre ({genre}) adds variety to your selection")
    
    # Comment on rating
    if rating >= 8.0:
        reasons.append(f"has an excellent rating of {rating}/10")
    elif rating >= 6.0:
        reasons.append(f"has a good rating of {rating}/10")
    else:
        reasons.append(f"has a rating of {rating}/10")
    
    # Comment on year
    if min_year <= year <= max_year:
        reasons.append(f"was released in {year} which fits your year range")
    else:
        reasons.append(f"was released in {year}")
    
    # Comment on predicted rating
    if predicted > 0:
        reasons.append(f"our AI predicts a rating of {predicted:.1f}/10")
    
    # Comment on heuristic score
    if heuristic > 0:
        reasons.append(f"scored {heuristic:.2f} on our heuristic ranking")
    
    # Combine into a full sentence
    explanation = f"**{title}** is recommended because: {', '.join(reasons)}."
    explanation += f" (Final Score: {final:.4f})"
    
    print(f"[Explanation] Generated explanation for: {title}")
    return explanation


# Allow running this file directly for testing
if __name__ == "__main__":
    # Test with a sample movie
    test_movie = {
        "title": "Inception",
        "genre": "Sci-Fi",
        "rating": 8.8,
        "year": 2010,
        "heuristic_score": 0.87,
        "final_score": 0.85,
        "predicted_rating": 8.5
    }
    test_prefs = {
        "genres": ["Sci-Fi", "Action"],
        "min_year": 2000,
        "max_year": 2024
    }
    
    explanation = generate_explanation(test_movie, test_prefs)
    print(explanation)
