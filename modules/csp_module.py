

import pandas as pd


def apply_constraints(df, preferences):
    
    # Keep a log of what we did at each step
    log = []
    original_count = len(df)
    log.append(f"Starting with {original_count} movies in the dataset.")
    
    # Extract preferences with defaults
    genres = preferences.get("genres", [])
    min_year = preferences.get("min_year", 1990)
    max_year = preferences.get("max_year", 2024)
    min_duration = preferences.get("min_duration", 60)
    max_duration = preferences.get("max_duration", 200)
    min_rating = preferences.get("min_rating", 1.0)
    
    # Start with the full dataset
    filtered = df.copy()
    
    # --- Apply constraint 1: Genre ---
    if genres:
        filtered = filtered[filtered["genre"].isin(genres)]
        log.append(f"After genre filter ({', '.join(genres)}): {len(filtered)} movies remain.")
        print(f"[CSP] Genre filter applied: {genres} -> {len(filtered)} movies")
    
    # --- Apply constraint 2: Year range ---
    filtered = filtered[
        (filtered["year"] >= min_year) & (filtered["year"] <= max_year)
    ]
    log.append(f"After year filter ({min_year}-{max_year}): {len(filtered)} movies remain.")
    print(f"[CSP] Year filter applied: {min_year}-{max_year} -> {len(filtered)} movies")
    
    # --- Apply constraint 3: Duration range ---
    filtered = filtered[
        (filtered["duration_minutes"] >= min_duration) & 
        (filtered["duration_minutes"] <= max_duration)
    ]
    log.append(f"After duration filter ({min_duration}-{max_duration} min): {len(filtered)} movies remain.")
    print(f"[CSP] Duration filter applied: {min_duration}-{max_duration} -> {len(filtered)} movies")
    
    # --- Apply constraint 4: Minimum rating ---
    filtered = filtered[filtered["rating"] >= min_rating]
    log.append(f"After rating filter (>= {min_rating}): {len(filtered)} movies remain.")
    print(f"[CSP] Rating filter applied: >= {min_rating} -> {len(filtered)} movies")
    
    # --- Constraint Relaxation ---
    # If no movies match, relax constraints one by one
    if len(filtered) == 0:
        log.append("No movies found! Relaxing constraints...")
        print("[CSP] No movies match all constraints. Relaxing...")
        
        # Try relaxing rating first (most flexible)
        filtered = df.copy()
        if genres:
            filtered = filtered[filtered["genre"].isin(genres)]
        filtered = filtered[
            (filtered["year"] >= min_year) & (filtered["year"] <= max_year)
        ]
        filtered = filtered[
            (filtered["duration_minutes"] >= min_duration) & 
            (filtered["duration_minutes"] <= max_duration)
        ]
        
        if len(filtered) > 0:
            log.append(f"Relaxed: Removed rating constraint -> {len(filtered)} movies found.")
            print(f"[CSP] Relaxed rating constraint -> {len(filtered)} movies")
            return filtered, log
        
        # Try relaxing duration too
        filtered = df.copy()
        if genres:
            filtered = filtered[filtered["genre"].isin(genres)]
        filtered = filtered[
            (filtered["year"] >= min_year) & (filtered["year"] <= max_year)
        ]
        
        if len(filtered) > 0:
            log.append(f"Relaxed: Removed rating + duration constraints -> {len(filtered)} movies found.")
            print(f"[CSP] Relaxed rating + duration -> {len(filtered)} movies")
            return filtered, log
        
        # Try relaxing year too
        filtered = df.copy()
        if genres:
            filtered = filtered[filtered["genre"].isin(genres)]
        
        if len(filtered) > 0:
            log.append(f"Relaxed: Removed rating + duration + year constraints -> {len(filtered)} movies found.")
            print(f"[CSP] Relaxed rating + duration + year -> {len(filtered)} movies")
            return filtered, log
        
        # Last resort: return all movies
        log.append("All constraints relaxed. Returning full dataset.")
        print("[CSP] All constraints relaxed. Returning full dataset.")
        return df.copy(), log
    
    log.append(f"Final result: {len(filtered)} movies satisfy all constraints.")
    return filtered, log


# Allow running this file directly for testing
if __name__ == "__main__":
    from utils.data_loader import load_movies
    
    df = load_movies()
    prefs = {
        "genres": ["Action", "Sci-Fi"],
        "min_year": 2000,
        "max_year": 2024,
        "min_duration": 90,
        "max_duration": 150,
        "min_rating": 6.0
    }
    filtered, log = apply_constraints(df, prefs)
    print("\n--- CSP Log ---")
    for line in log:
        print(line)
    print(f"\nFiltered movies: {len(filtered)}")
