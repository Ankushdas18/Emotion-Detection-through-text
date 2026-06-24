import streamlit as st
import pickle
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences



MAX_LEN = 60



@st.cache_resource
def load_files():
    model = load_model("emotion_model.h5")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_files()



emotion_emoji = {
    "joy":"😊",
    "love":"❤️",
    "gratitude":"🙏",
    "fear":"😨",
    "anger":"😡",
    "sadness":"😢",
    "surprise":"😲",
    "disgust":"🤢",
    "admiration":"👏",
    "amusement":"😂",
    "approval":"👍",
    "caring":"🤗",
    "confusion":"🤔",
    "curiosity":"🧐",
    "desire":"😍",
    "disappointment":"😞",
    "disapproval":"👎",
    "embarrassment":"😳",
    "excitement":"🎉",
    "grief":"💔",
    "nervousness":"😬",
    "optimism":"🌞",
    "pride":"🏆",
    "realization":"💡",
    "relief":"😌",
    "remorse":"😔",
    "neutral":"😐",
    "annoyance":"🙄"
}



st.set_page_config(
    page_title="GoEmotions AI",
    page_icon="😊",
    layout="wide"
)

st.title("😊 GoEmotions AI Detector")
st.markdown(
    "Detect **28 different emotions** from text using TensorFlow & GoEmotions."
)



text = st.text_area(
    "Enter text",
    height=150,
    placeholder="Type something..."
)



if st.button("Analyze Emotion"):

    if len(text.strip()) == 0:
        st.warning("Please enter text.")
        st.stop()

    seq = tokenizer.texts_to_sequences([text])

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    emotions = label_encoder.classes_

    results = pd.DataFrame({
        "Emotion": emotions,
        "Confidence": prediction
    })

    results = results.sort_values(
        by="Confidence",
        ascending=False
    )

    top3 = results.head(3)

   

    top_emotion = top3.iloc[0]["Emotion"]
    top_score = top3.iloc[0]["Confidence"] * 100

    emoji = emotion_emoji.get(top_emotion, "😊")

    st.success(
        f"{emoji} Predicted Emotion: {top_emotion.upper()}"
    )

    st.info(
        f"Confidence: {top_score:.2f}%"
    )

   

    st.subheader("🏆 Top 3 Emotions")

    for _, row in top3.iterrows():

        emo = row["Emotion"]
        score = row["Confidence"] * 100

        emoji = emotion_emoji.get(emo, "😊")

        st.write(
            f"{emoji} {emo} : {score:.2f}%"
        )

        st.progress(float(row["Confidence"]))

  

    st.subheader("📊 Emotion Distribution")

    chart_df = results.head(10)

    st.bar_chart(
        chart_df.set_index("Emotion")
    )

    

    with st.expander(
        "View All Emotion Scores"
    ):

        results["Confidence"] = (
            results["Confidence"] * 100
        ).round(2)

        st.dataframe(
            results,
            use_container_width=True
        )