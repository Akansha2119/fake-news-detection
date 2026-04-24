import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

# Load dataset
fake = pd.read_csv("fake.csv")
real = pd.read_csv("true.csv")

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real]).sample(frac=1, random_state=42)

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df["text"] = df["text"].apply(clean_text)

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Model
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X, y)

# UI
st.title("📰 Fake News Detection App")

user_input = st.text_area("Enter News Text")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)

    if prediction[0] == 1:
        st.success("✅ REAL NEWS")
    else:
        st.error("❌ FAKE NEWS")