

import pandas as pd
import numpy as np
import os
import random


def generate_sample_movies(filepath):
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Define possible values for each column
    genres = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi", "Thriller", "Animation"]
    languages = ["English", "Spanish", "French", "Korean", "Japanese"]
    
    # Movie title parts for generating realistic-sounding names
    adjectives = [
        "The Last", "Dark", "Lost", "Silent", "Eternal", "Broken", "Hidden",
        "Final", "Crimson", "Shadow", "Golden", "Midnight", "Iron", "Frozen",
        "Savage", "Rising", "Falling", "Electric", "Neon", "Phantom"
    ]
    nouns = [
        "Dawn", "Knight", "World", "Echo", "Horizon", "Storm", "Legacy",
        "Empire", "Dream", "Voyage", "Hunter", "Code", "Signal", "Fury",
        "Quest", "Realm", "Frontier", "Circuit", "Abyss", "Pulse",
        "Rift", "Blade", "Chronicle", "Spark", "Mirage", "Vortex"
    ]
    
    movies = []
    
    for i in range(1, 121):
        # Pick a random title from combinations
        title = f"{random.choice(adjectives)} {random.choice(nouns)}"
        # Add a number suffix if title already exists (to avoid duplicates)
        title = f"{title} {i}" if i > 40 else title
        
        genre = random.choice(genres)
        year = random.randint(1990, 2024)
        duration = random.randint(80, 180)
        rating = round(random.uniform(1.0, 10.0), 1)
        votes = random.randint(1000, 500000)
        language = random.choice(languages)
        
        movies.append({
            "movie_id": i,
            "title": title,
            "genre": genre,
            "year": year,
            "duration_minutes": duration,
            "rating": rating,
            "votes": votes,
            "language": language
        })
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(movies)
    
    # Make sure the data directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    df.to_csv(filepath, index=False)
    print(f"[data_loader] Generated sample dataset with {len(df)} movies at: {filepath}")


def load_movies():
    
    # Determine the path to movies.csv (relative to project root)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filepath = os.path.join(base_dir, "data", "movies.csv")
    
    # Generate sample data if file doesn't exist
    if not os.path.exists(filepath):
        print("[data_loader] movies.csv not found. Generating sample dataset...")
        generate_sample_movies(filepath)
    
    try:
        # Load the CSV file
        df = pd.read_csv(filepath)
        print(f"[data_loader] Loaded {len(df)} movies from {filepath}")
        
        # Clean missing values - drop rows with any NaN
        original_count = len(df)
        df = df.dropna()
        
        if len(df) < original_count:
            print(f"[data_loader] Removed {original_count - len(df)} rows with missing values")
        
        # Make sure movie_id is integer
        df["movie_id"] = df["movie_id"].astype(int)
        
        # Make sure rating is float
        df["rating"] = df["rating"].astype(float)
        
        return df
    
    except Exception as e:
        print(f"[data_loader] Error loading data: {e}")
        # Return empty DataFrame with correct columns as fallback
        return pd.DataFrame(columns=[
            "movie_id", "title", "genre", "year", 
            "duration_minutes", "rating", "votes", "language"
        ])


# Allow running this file directly for testing
if __name__ == "__main__":
    df = load_movies()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nGenre distribution:")
    print(df["genre"].value_counts())
