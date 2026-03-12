import streamlit as st
from model import predict_news

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection System")
st.write("Check whether a news article is **Real or Fake** using AI.")

st.markdown("---")

# News input
news_input = st.text_area(
    "Paste News Article Here",
    height=200,
    placeholder="Enter the news text you want to verify..."
)

st.markdown("")

col1, col2 = st.columns(2)

with col1:
    check_btn = st.button("🔍 Analyze News")

with col2:
    clear_btn = st.button("🗑 Clear")

# Clear text
if clear_btn:
    news_input = ""

# Prediction
if check_btn:

    if news_input.strip() == "":
        st.warning("⚠ Please enter news text first")
    else:

        with st.spinner("Analyzing news..."):

            result = predict_news(news_input)

        st.markdown("### Result")

        if "Fake" in result:
            st.error("🚫 This News is FAKE")
        else:
            st.success("✅ This News is REAL")

        st.markdown("---")

        st.subheader("Entered News")
        st.write(news_input)