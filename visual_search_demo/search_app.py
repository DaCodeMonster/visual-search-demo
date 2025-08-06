
import os
import streamlit as st
import pandas as pd
from PIL import Image
from sentence_transformers import SentenceTransformer, util

# Load data and model
@st.cache_data
def load_data():
    return pd.read_csv("captions.csv")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data
def embed_captions(_model, df):
    return _model.encode(df["Caption"].tolist(), convert_to_tensor=True)

# UI starts here
st.set_page_config(page_title="EquipmentShare Visual Search", layout="wide")

st.markdown("""
    <style>
        .main {
            background-color: #f5f5f5;
            font-family: 'Segoe UI', sans-serif;
        }
        header {
            background: white;
            padding: 1rem 2rem;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        header img {
            height: 40px;
        }
        .search-box {
            padding: 2rem;
            background: white;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
            border-radius: 8px;
            margin-bottom: 2rem;
        }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<header>
    <div style='display: flex; align-items: center; gap: 1rem;'>
        <img src='https://www.equipmentshare.com/images/logo-blue.svg' alt='EquipmentShare logo'>
        <h2>Visual Search AI Dashboard</h2>
    </div>
    <span style='background: orange; padding: 0.3rem 0.7rem; border-radius: 5px; color: white;'>Prototype</span>
</header>
""", unsafe_allow_html=True)

st.markdown("""<div class='search-box'>""", unsafe_allow_html=True)

query = st.text_input("Search for a scene (e.g. 'person in red vest near forklift')")

st.markdown("""</div>""", unsafe_allow_html=True)

# Load embeddings and search
if query:
    df = load_data()
    model = load_model()
    caption_embeddings = embed_captions(model, df)
    query_embedding = model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_embedding, caption_embeddings)[0].cpu().numpy()
    df["Score"] = scores
    results = df.sort_values("Score", ascending=False).head(12)

    st.markdown("### Top Matches:")
    cols = st.columns(3)
    for i, (_, row) in enumerate(results.iterrows()):
        with cols[i % 3]:
            st.image(row["Frame"], caption=row["Caption"], use_column_width=True)
