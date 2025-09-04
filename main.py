import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np


st.title("Financial News Sentiment Analysis")
st.write("This model will tell you if a financial news is positive or negative by using Natural Language Processing")
with st.spinner("Loading Model...."):
    new_model = tf.keras.models.load_model("best_model.h5",custom_objects={"KerasLayer": hub.KerasLayer})



pred_news_text = st.text_input("Enter your Financial News")
pred_prob = new_model.predict([pred_news_text])
pred_label = tf.squeeze(tf.round(pred_prob)).numpy()


if st.button("Check"):
    st.subheader("AI thinks that ...")
    
    # Get the raw probability value
    prob_value = pred_prob[0][0]

    if pred_label > 0:
        # Confidence for positive news is the probability itself
        confidence = prob_value * 100
        st.write(
            f"It's a **Positive** News. 👍 Confidence Level is {confidence:.2f}%")
    else:
        # Confidence for negative news is (1 - probability)
        confidence = (1 - prob_value) * 100
        st.write(
            f"It's a **Negative** News. 👎 Confidence Level is {confidence:.2f}%")






