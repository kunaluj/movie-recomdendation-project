import streamlit as st
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# -------------------------------
# PATH SETUP
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

model_path = os.path.join(BASE_DIR, "outputs", "model.pkl")
scaler_path = os.path.join(BASE_DIR, "outputs", "scaler.pkl")
data_path = os.path.join(BASE_DIR, "data", "tmdb_5000_movies.csv")

# -------------------------------
# LOAD MODEL & DATA
# -------------------------------
model = pickle.load(open(model_path, "rb"))
scaler = pickle.load(open(scaler_path, "rb"))

df = pd.read_csv(data_path)

# Select useful columns
df = df[['title','budget','popularity','runtime','vote_average','vote_count']].dropna()

# -------------------------------
# TITLE
# -------------------------------
st.title("🎬 Movie Success Predictor")

# -------------------------------
# USER INPUT
# -------------------------------
movie_name = st.selectbox("Select a Movie", df['title'].values)

movie = df[df['title'] == movie_name].iloc[0]

st.subheader("📊 Movie Details")
st.json(movie.to_dict())   # FIXED (no Arrow error)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("Predict Success"):

    # Convert to DataFrame (IMPORTANT FIX)
    data = pd.DataFrame([{
        "budget": movie['budget'],
        "popularity": movie['popularity'],
        "runtime": movie['runtime'],
        "vote_average": movie['vote_average'],
        "vote_count": movie['vote_count']
    }])

    data_scaled = scaler.transform(data)
    pred = model.predict(data)

    st.subheader("Prediction Result")

    if pred[0] == 1:
        st.success("🔥 This movie is a HIT!")
    else:
        st.error("❌ This movie is NOT a hit")

# -------------------------------
# MODEL EVALUATION
# -------------------------------
st.subheader("📊 Confusion Matrix")

# Prepare full dataset
df_model = df[['budget','popularity','runtime','vote_average','vote_count']]
X = df_model
y = (df['vote_average'] > 6).astype(int)

# Scale + Predict
X_scaled = scaler.transform(X)
y_pred = model.predict(X)

# Confusion Matrix
cm = confusion_matrix(y, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', ax=ax)
st.pyplot(fig)

# -------------------------------
# PREDICTION OUTPUT (0/1)
# -------------------------------
st.subheader("🔢 Prediction Output (0 / 1)")
st.write(y_pred[:20])

# -------------------------------
# TABLE VIEW
# -------------------------------
st.subheader("📋 Prediction Table")

result_df = df_model.copy()
result_df['Actual'] = y.values
result_df['Predicted'] = y_pred

st.dataframe(result_df.head(20))