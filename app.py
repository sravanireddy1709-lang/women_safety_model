import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.title("🚨 Women Safety Detection System")

# Load dataset
df = pd.read_csv("women_safety.csv")
df.columns = df.columns.str.strip()

texts = df["Text"].astype(str).values

# Create tokenizer
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

# Load model
model = load_model("women_safety_model.h5")

# User input
message = st.text_area("Enter a message:")

if st.button("Check Safety"):

    seq = tokenizer.texts_to_sequences([message])
    padded = pad_sequences(seq, maxlen=12, padding="post")

    prediction = model.predict(padded, verbose=0)[0][0]

    st.write(f"Confidence Score: {prediction:.4f}")

    if prediction >= 0.5:
        st.error("🚨 UNSAFE ALERT ❗")
    else:
        st.success("✅ SAFE MESSAGE 😊")