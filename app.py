
import streamlit as st
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import NearestNeighbors

st.title("🎬 Movie Recommendation System")

movies = pickle.load(open("movies.pkl","rb"))

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

knn = NearestNeighbors(metric='cosine', algorithm='brute')
knn.fit(vectors)

def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances, indices = knn.kneighbors([vectors[index]], n_neighbors=6)
    return [movies.iloc[i].title for i in indices[0][1:]]

selected_movie = st.selectbox("Select Movie", movies['title'].values)

if st.button("Recommend"):
    results = recommend(selected_movie)
    for movie in results:
        st.write(movie)
