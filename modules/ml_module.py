

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def cluster_movies(df):
    
    # Work on a copy
    result = df.copy()
    
    # Encode genre as a number (e.g., Action=0, Comedy=1, ...)
    le = LabelEncoder()
    result["genre_encoded"] = le.fit_transform(result["genre"])
    
    # Select features for clustering
    features = result[["genre_encoded", "rating", "duration_minutes", "year"]].values
    
    # Normalize features to same scale (0-1)
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply K-Means with 5 clusters
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    result["cluster"] = kmeans.fit_predict(features_scaled)
    
    print(f"[ML] K-Means clustering done. Cluster distribution:")
    print(result["cluster"].value_counts().sort_index().to_string())
    
    return result


def predict_ratings(df):
    
    result = df.copy()
    
    # Make sure genre_encoded exists
    if "genre_encoded" not in result.columns:
        le = LabelEncoder()
        result["genre_encoded"] = le.fit_transform(result["genre"])
    
    # Normalize votes to 0-1 range
    min_v = result["votes"].min()
    max_v = result["votes"].max()
    if max_v > min_v:
        result["votes_normalized"] = (result["votes"] - min_v) / (max_v - min_v)
    else:
        result["votes_normalized"] = 0.5
    
    # Prepare input features and target
    feature_cols = ["genre_encoded", "duration_minutes", "year", "votes_normalized"]
    X = result[feature_cols].values
    y = result["rating"].values
    
    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    try:
        # Train MLPRegressor (simple neural network)
        mlp = MLPRegressor(
            hidden_layer_sizes=(32, 16),  # 2 hidden layers
            max_iter=500,
            random_state=42,
            learning_rate_init=0.01
        )
        mlp.fit(X_scaled, y)
        
        # Predict ratings
        predictions = mlp.predict(X_scaled)
        
        # Clip predictions to valid range (1-10)
        predictions = np.clip(predictions, 1.0, 10.0)
        result["predicted_rating"] = np.round(predictions, 2)
        
        print(f"[ML] ANN rating prediction done. "
              f"Mean error: {np.mean(np.abs(y - predictions)):.2f}")
    
    except Exception as e:
        # Fallback: simple linear formula if MLPRegressor fails
        print(f"[ML] MLPRegressor failed ({e}). Using fallback formula.")
        result["predicted_rating"] = (
            result["rating"] * 0.7 + 
            result["votes_normalized"] * 2.0 + 
            1.0
        ).clip(1.0, 10.0).round(2)
    
    return result


# Allow running this file directly for testing
if __name__ == "__main__":
    from utils.data_loader import load_movies
    
    df = load_movies()
    
    # Test clustering
    df = cluster_movies(df)
    print("\nCluster assignments (first 10):")
    print(df[["title", "genre", "cluster"]].head(10))
    
    # Test prediction
    df = predict_ratings(df)
    print("\nPredicted vs Actual (first 10):")
    print(df[["title", "rating", "predicted_rating"]].head(10))
