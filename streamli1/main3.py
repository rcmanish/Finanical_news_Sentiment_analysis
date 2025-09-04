import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Financial Sentiment Analysis",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MODEL LOADING (Cached for performance) ---
@st.cache_resource
def load_sentiment_model():
    """Loads the pre-trained sentiment analysis model from an H5 file."""
    model_path = "best_model.h5"  # Ensure this file is in the root directory
    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={"KerasLayer": hub.KerasLayer}
        )
        return model
    except Exception as e:
        st.error(f"Error loading the model: {e}", icon="🚨")
        return None

model = load_sentiment_model()

# --- SIDEBAR ---
with st.sidebar:
    st.image(
        "https://user-images.githubusercontent.com/88341388/232018228-e8e76fff-1b4b-4dc8-b7f5-26e6d74b29e2.gif"
    )
    st.title("Financial Sentiment Analyzer")
    st.info(
        "This app uses a Bidirectional LSTM model to classify the sentiment of financial news headlines as either **Positive** or **Negative**. "
    )
    st.subheader("Try an Example")
    example_headlines = {
        "Positive 👍": "Tech giant reports record-breaking profits, boosting investor confidence.",
        "Negative 👎": "Fears of recession grow as new inflation data shows unexpected surge."
    }
    selected_example = st.radio("Choose an example:", list(example_headlines.keys()))
    example_text = example_headlines[selected_example]

# --- MAIN CONTENT ---
st.title("Analyze Financial News Sentiment")
st.markdown("Enter a headline below to see if its sentiment is positive or negative.")

news_text = st.text_area("Enter News Headline Here:", value=example_text, height=150)

if st.button("Analyze Sentiment", type="primary"):
    if model is not None and news_text.strip():
        with st.spinner("🧠 Analyzing..."):
            # Prediction logic
            pred_prob = model.predict([news_text], verbose=0)
            prob_value = pred_prob[0][0]
            sentiment = "Positive" if prob_value > 0.5 else "Negative"
            confidence = prob_value * 100 if sentiment == "Positive" else (1 - prob_value) * 100

            # Display results
            st.markdown("---")
            st.subheader("Analysis Results")
            
            col1, col2 = st.columns(2)
            with col1:
                if sentiment == "Positive":
                    st.metric(label="Predicted Sentiment", value="Positive ✅", delta="Favorable Outlook")
                else:
                    st.metric(label="Predicted Sentiment", value="Negative ❌", delta="Unfavorable Outlook", delta_color="inverse")
            
            with col2:
                st.metric(label="Confidence Level", value=f"{confidence:.2f}%")

            # Progress bar for visual confidence
            st.progress(prob_value)

            with st.expander("See Prediction Details"):
                st.write(f"- Raw Model Output (Probability): `{prob_value:.4f}`")
                st.write(f"- Classification Threshold: `0.5`")
                st.write(f"- A score > 0.5 indicates Positive sentiment.")
    else:
        st.error("Please enter a news headline to analyze.", icon="✍️")