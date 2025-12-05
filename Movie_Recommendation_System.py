# File: Movie_Recommendation_System.py

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 1. Load Movie Dataset
# -----------------------------
# Make sure 'movies.csv' is in the same folder as this script.
# It should have columns: title, genres

data = pd.read_csv("movies.csv")

print("✅ Dataset Loaded Successfully!")
print(data.head())

# -----------------------------
# 2. Convert Genres into Vectors
# -----------------------------
# Fill any missing genres with empty strings
data['genres'] = data['genres'].fillna('')

# Convert text data into numeric matrix
vectorizer = CountVectorizer(stop_words='english')
genre_matrix = vectorizer.fit_transform(data['genres'])

# Compute cosine similarity between all movies
similarity = cosine_similarity(genre_matrix, genre_matrix)

# -----------------------------
# 3. Function to Recommend Movies
# -----------------------------
def recommend_movie(title, n=5):
    if title not in data['title'].values:
        print("❌ Movie not found in database.")
        return

    # Get index of the selected movie
    index = data[data['title'] == title].index[0]

    # Get similarity scores
    sim_scores = list(enumerate(similarity[index]))

    # Sort movies based on similarity scores (descending)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip the first (same movie), show next n
    sim_scores = sim_scores[1:n+1]

    # Get recommended movie titles
    movie_indices = [i[0] for i in sim_scores]
    recommended_movies = data['title'].iloc[movie_indices]

    print(f"\n🎬 Because you liked **{title}**, you might also enjoy:")
    for movie in recommended_movies:
        print(f"👉 {movie}")

# -----------------------------
# 4. Try the Recommendation System
# -----------------------------
movie_name = input("\nEnter a movie title: ")
recommend_movie(movie_name, n=5)
