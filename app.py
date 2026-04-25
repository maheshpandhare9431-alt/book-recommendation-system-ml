import streamlit as st
import pandas as pd
import pickle
import numpy as np

# ---------- Page Configuration ----------
st.set_page_config(page_title="📚 Book Recommender", layout="wide")

# ---------- Load Data ----------

@st.cache_data
def load_popular_books():
    with open("popular.pkl", "rb") as f:
        df = pickle.load(f)
    df = df.head(50).copy()
    df["avg_rating"] = df["avg_rating"].round(1)
    df.reset_index(drop=True, inplace=True)
    return df

@st.cache_data
def load_model_data():
    with open("books.pkl", "rb") as f:
        books = pickle.load(f)
    with open("pt.pkl", "rb") as f:
        pt = pickle.load(f)
    with open("similarity_score.pkl", "rb") as f:
        similarity_score = pickle.load(f)
    return books, pt, similarity_score

popular_df = load_popular_books()
books, pt, similarity_score = load_model_data()

# ---------- Recommendation Logic ----------

def recommend(book_name):
    index = np.where(pt.index == book_name)[0][0]
    similar_items = sorted(
        list(enumerate(similarity_score[index])),
        key=lambda x: x[1],
        reverse=True
    )[1:5]

    data = []
    for i in similar_items:
        item = []
        temp_df = books[books['Book-Title'] == pt.index[i[0]]]
        item.extend(list(temp_df.drop_duplicates('Book-Title')['Book-Title'].values))
        item.extend(list(temp_df.drop_duplicates('Book-Title')['Book-Author'].values))
        item.extend(list(temp_df.drop_duplicates('Book-Title')['Image-URL-M'].values))
        data.append(item)
    return data

# ---------- CSS Styling ----------

st.markdown("""
    <style>
    .book-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 16px;
        box-shadow: 0 6px 16px rgba(0,0,0,0.1);
        margin-bottom: 25px;
        text-align: center;
        height: 100%;
        transition: transform 0.2s ease;
    }
    .book-card:hover {
        transform: translateY(-5px);
    }
    .book-img {
        width: 100%;
        height: 240px;
        object-fit: cover;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .book-title {
        font-weight: 700;
        font-size: 17px;
        color: #333333;
        margin-bottom: 6px;
    }
    .book-author {
        font-size: 15px;
        color: #6c757d;
        margin-bottom: 6px;
    }
    .book-meta {
        font-size: 13px;
        color: #444;
        background-color: #fff3cd;
        padding: 6px 12px;
        border-radius: 8px;
        display: inline-block;
        margin-top: 8px;
    }
    section[data-testid="stSidebar"] {
        background-color: #f7f9fc;
        padding: 1.5rem;
        border-right: 1px solid #e0e0e0;
    }
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        color: #4B0082;
    }
    .css-1v0mbdj.edgvbvh3 {
        font-weight: 600;
        color: #333;
        font-size: 16px;
    }
    .css-1cpxqw2.edgvbvh3 {
        color: #008B8B;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📚 Navigation")
    st.markdown("Explore popular reads or get personalized book suggestions.")
    view_mode = st.selectbox("📌 Choose View", ["Top 50 Books", "Get Recommendations"])

# ---------- Top 50 Books ----------
if view_mode == "Top 50 Books":
    st.markdown(
        "<h1 style='text-align:center; color:#4B0082;'>🌟 Top 50 Popular Books 🌟</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align:center; font-size:18px;'>Ranked by average rating and number of readers</p>",
        unsafe_allow_html=True
    )
    st.write("---")

    cols = st.columns(4)
    for idx, row in enumerate(popular_df.itertuples(), start=1):
        col = cols[(idx - 1) % 4]
        with col:
            st.markdown(f"""
                <div class="book-card">
                    <img src="{row._3}" class="book-img" alt="Book Cover" />
                    <div class="book-title">#{idx}. {row._1}</div>
                    <div class="book-author">by {row._2}</div>
                    <div class="book-meta">⭐ {row.avg_rating} | 👥 {row.num_ratings}</div>
                </div>
            """, unsafe_allow_html=True)

# ---------- Recommendation Section ----------
elif view_mode == "Get Recommendations":
    st.markdown(
        "<h1 style='text-align:center; color:#008B8B;'>🔍 Book Recommender</h1>",
        unsafe_allow_html=True
    )
    st.write("---")

    book_list = pt.index.values
    selected_book = st.selectbox(
        "📖 Type or select a book to get recommendations",
        ["--select--"] + list(book_list)
    )

    if selected_book != "--select--":
        recs = recommend(selected_book)
        st.markdown(f"### 🧠 Books similar to: **{selected_book}**")
        cols = st.columns(4)
        for idx, rec in enumerate(recs):
            col = cols[idx % 4]
            with col:
                st.markdown(f"""
                    <div class="book-card">
                        <img src="{rec[2]}" class="book-img" alt="Book Cover" />
                        <div class="book-title">{rec[0]}</div>
                        <div class="book-author">by {rec[1]}</div>
                    </div>
                """, unsafe_allow_html=True)
