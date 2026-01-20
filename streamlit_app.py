import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------
# App Config
# ----------------------------------
st.set_page_config(
    page_title="Swiggy Restaurant Recommendation",
    layout="wide"
)

st.title("🍽️ Swiggy Restaurant Recommendation System")
st.write("Get restaurant recommendations based on your preferences")

# ----------------------------------
# Load Data & Models
# ----------------------------------
@st.cache_data
def load_data():
    cleaned = pd.read_csv("swiggy_cleaned_data.csv")
    encoded = pd.read_csv("swiggy_encoded_final_data.csv")
    return cleaned, encoded

@st.cache_resource
def load_models():
    city_encoder = pickle.load(open("Models/encoder_city.pkl", "rb"))
    cuisine_encoder = pickle.load(open("Models/encoder_cuisine.pkl", "rb"))
    scaler = pickle.load(open("Models/scaler.pkl", "rb"))
    return city_encoder, cuisine_encoder, scaler

cleaned_df, encoded_df = load_data()
city_encoder, cuisine_encoder, scaler = load_models()

# ----------------------------------
# Sidebar – User Inputs
# ----------------------------------
st.sidebar.header("🎯 Your Preferences")

city = st.sidebar.selectbox(
    "Select City",
    sorted(cleaned_df["city"].unique())
)

cuisine = st.sidebar.multiselect(
    "Select Cuisine(s)",
    sorted(
        set(
            c.strip()
            for sub in cleaned_df["cuisine"].dropna().str.split(",")
            for c in sub
        )
    )
)

rating = st.sidebar.slider("Minimum Rating", 1.0, 5.0, 4.0, 0.1)
cost = st.sidebar.slider("Approx Cost for Two", 50, 2000, 500, 50)

top_n = st.sidebar.slider("Number of Recommendations", 5, 20, 10)

# Recommendation Logic

def recommend_restaurants(city, cuisine, rating, cost, top_n):

    # ---- Encode City ----
    city_encoded = city_encoder.transform([[city]])

    # ---- Encode Cuisine ----
    cuisine_input = cuisine if cuisine else []
    cuisine_encoded = cuisine_encoder.transform([cuisine_input])

    # ---- Scale Numeric ----
    numeric_input = pd.DataFrame(
        [[rating, 0, cost]],
        columns=["rating", "rating_count", "cost"]
    )
    numeric_scaled = scaler.transform(numeric_input)

    # ---- Combine All Features ----
    user_vector = np.concatenate(
        [numeric_scaled, city_encoded, cuisine_encoded],
        axis=1
    )

    # ---- Cosine Similarity ----
    similarity = cosine_similarity(user_vector, encoded_df)[0]

    cleaned_df["similarity"] = similarity

    # ---- Filter + Sort ----
    results = (
        cleaned_df[
            (cleaned_df["city"] == city) &
            (cleaned_df["rating"] >= rating)
        ]
        .sort_values("similarity", ascending=False)
        .head(top_n)
    )

    return results

# Run Recommendation

if st.button("🔍 Recommend Restaurants"):
    results = recommend_restaurants(city, cuisine, rating, cost, top_n)

    if results.empty:
        st.warning("No restaurants found for given preferences.")
    else:
        st.success(f"Top {len(results)} Recommended Restaurants")

        st.dataframe(
            results[
                ["name", "city", "cuisine", "rating", "rating_count", "cost"]
            ].reset_index(drop=True)
        )

       


st.markdown("---")
st.caption("Swiggy Restaurant Recommendation System | Streamlit + ML")
