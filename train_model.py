import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# =====================================
# DATASET
# =====================================

safe_messages = [
    "I am safe at home",
    "Reached home safely",
    "I am with my friends",
    "Studying in classroom",
    "Everything is fine",
    "I am going to market",
    "Had dinner with family",
    "Watching TV at home",
    "Enjoying my day",
    "I am okay dont worry",
    "Sleeping peacefully",
    "Walking with family",
    "At office working",
    "Talking with friends",
    "Reading book in library",
    "Cooking at home",
    "Attending online class",
    "Going to school",
    "Playing games happily",
    "Relaxing at home",
    "I am going home safely",
    "Reached destination safely",
    "Traveling with family",
    "Having lunch with friends",
    "Enjoying vacation safely",
    "Going to college",
    "Returning home safely",
    "Everything is normal",
    "No problems here",
    "Having a good day"
]

unsafe_messages = [
    "Help me I am in danger",
    "Someone is following me",
    "I am scared please help",
    "Emergency call police",
    "Stranger is harassing me",
    "I think I am unsafe here",
    "Please save me immediately",
    "I am being chased",
    "I need urgent help",
    "Call police now",
    "Someone tried to attack me",
    "I am locked and cannot get out",
    "I feel unsafe in this area",
    "Help me quickly",
    "I am lost and scared",
    "I am in trouble please come fast",
    "Not safe here help me",
    "They are not letting me go",
    "I am afraid for my life",
    "Please help emergency situation",
    "Someone is stalking me",
    "I need help right now",
    "Please rescue me",
    "I am trapped",
    "Call emergency services",
    "Someone is threatening me",
    "I fear for my safety",
    "Danger danger help me",
    "I am being followed",
    "Need police assistance"
]

texts = safe_messages + unsafe_messages
labels = [0] * len(safe_messages) + [1] * len(unsafe_messages)

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

# =====================================
# PREPROCESSING
# =====================================

tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(df["text"])

sequences = tokenizer.texts_to_sequences(df["text"])
padded = pad_sequences(sequences, maxlen=12, padding="post")

X = padded
y = df["label"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# BUILD LSTM MODEL
# =====================================

model = Sequential()

model.add(Embedding(5000, 32))
model.add(LSTM(64))
model.add(Dense(32, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# TRAIN MODEL
# =====================================

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_test, y_test),
    verbose=1
)

# =====================================
# EVALUATE MODEL
# =====================================

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# =====================================
# PREDICTION FUNCTION
# =====================================

def predict_safety(message):
    seq = tokenizer.texts_to_sequences([message])
    padded_seq = pad_sequences(seq, maxlen=12, padding="post")

    prediction = model.predict(padded_seq, verbose=0)[0][0]

    print("\n--------------------------------")
    print("Message:", message)
    print("Prediction Score:", round(float(prediction), 4))

    if prediction >= 0.5:
        print("🚨 UNSAFE ALERT")
    else:
        print("✅ SAFE MESSAGE")

    print("--------------------------------")

# =====================================
# TEST CASES
# =====================================

predict_safety("Help me someone is following me")
predict_safety("Emergency call police immediately")
predict_safety("I am going home safely")
predict_safety("Walking with my family")
predict_safety("Enjoying lunch with friends")