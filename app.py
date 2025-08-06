import streamlit as st
import pandas as pd
import numpy as np
import pickle
import requests
import time


with open("movie_recommender.pkl", "rb") as f:
    saved = pickle.load(f)

tfidf = saved['tfidf']
tfidf_matrix = saved['tfidf_matrix']
nn = saved['nn']
data2 = saved['data']

API_KEY = '5ca3a658c972f7e20dd7597973e25424'

def fetch_poster(title):
    try:
        url = f'https://api.themoviedb.org/3/search/movie?api_key={API_KEY}&query={title}'
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=5)

        if response.status_code != 200:
            return "https://via.placeholder.com/300x450?text=No+Poster"

        data = response.json()
        if not data['results']:
            return "https://via.placeholder.com/300x450?text=No+Poster"

        poster_path = data['results'][0].get('poster_path')
        if not poster_path:
            return "https://via.placeholder.com/300x450?text=No+Poster"

        return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except:
        return "https://via.placeholder.com/300x450?text=No+Poster"

def recommend_movies(language, genre, year=None, director=None, n_recommendations=30, min_rating=6.0):
    query = language + ' ' + genre
    if director:
        query += ' ' + director
    if year:
        query += ' ' + str(year)

    query_vec = tfidf.transform([query])
    distances, indices = nn.kneighbors(query_vec, n_neighbors=300)
    matches = data2.iloc[indices[0]].copy()

    good_movies = matches[matches['rating'] >= min_rating]

    if len(good_movies) < n_recommendations:
        needed = n_recommendations - len(good_movies)
        filler = matches[matches['rating'] < min_rating].sample(n=needed, replace=True, random_state=np.random.randint(0, 10000))
        final = pd.concat([good_movies, filler])
    else:
        final = good_movies

    final = final.sample(n=min(n_recommendations, len(final)), random_state=np.random.randint(0, 10000))
    return final[['title', 'language', 'genre', 'director', 'year', 'rating']]


st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 AI Movie Recommender")

# Input fields
lang_input = st.text_input("Enter Language (required)", placeholder="e.g. hindi, english, tamil")
genre_input = st.text_input("Enter Genre (required)", placeholder="e.g. action, drama, thriller")
year_input = st.text_input("Enter Year (optional)", placeholder="e.g. 2022")
director_input = st.text_input("Enter Director Name (optional)", placeholder="e.g. rajamouli")


if st.button("🎥 Recommend Movies"):
    language = lang_input.strip().lower()
    genre = genre_input.strip().lower()
    year = year_input.strip()
    director = director_input.strip().lower()

    if not language or not genre:
        st.warning("❗ Please enter both Language and Genre.")
    else:
        recs = recommend_movies(language, genre, year if year else None, director if director else None)
        if recs.empty:
            st.error("❌ No matching movies found. Try different input.")
        else:
            st.success("✅ Top 30 Recommended Movies:")
            for i in range(0, len(recs), 5):
                cols = st.columns(5)
                for col, j in zip(cols, range(i, min(i + 5, len(recs)))):
                    row = recs.iloc[j]
                    poster_url = fetch_poster(row['title'])
                    with col:
                        st.image(poster_url, width=150)
                        st.caption(f"🎬 {row['title']} ({row['year']})\n⭐ {row['rating']}")


if st.button("🔁 Refresh App"):
    st.experimental_rerun()
