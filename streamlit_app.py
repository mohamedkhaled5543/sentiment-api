import streamlit as st
import requests

API_URL = "https://sentiment-api.fastapicloud.dev/predict-sentiment"

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎬", layout="centered")

st.title("🎬 Movie review sentiment analyzer")
st.caption("FastAPI + scikit-learn (TF-IDF + Logistic Regression, 90% accuracy) — deployed on FastAPI Cloud")

review = st.text_area(
    "Enter a movie review",
    placeholder="This movie was absolutely amazing, the acting and story blew me away...",
    height=150,
)

if st.button("Analyze sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        with st.spinner("Calling the API..."):
            try:
                response = requests.post(API_URL, json={"review": review}, timeout=15)
                response.raise_for_status()
                data = response.json()

                sentiment = data.get("sentiment", "unknown")
                confidence = data.get("confidence", 0)

                if sentiment == "positive":
                    st.success(f"**Positive** 🟢 — confidence: {confidence:.2%}")
                else:
                    st.error(f"**Negative** 🔴 — confidence: {confidence:.2%}")

                st.progress(confidence)

            except requests.exceptions.RequestException as e:
                st.error(f"API request failed: {e}")

st.divider()
st.caption("Built by Mohamed Khaled · [GitHub](https://github.com/mohamedkhaled5543/sentiment-api)")
