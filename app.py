from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import string
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# ------------------ CONFIGURATION ------------------

MODEL_FILE = "model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"

# 🔥 Your Exact Dataset Location
DATA_FILE = r"C:\Users\JIJAU\OneDrive\Desktop\spam_sms_project\spam.csv"

# ------------------ TRAIN MODEL FUNCTION ------------------

def train_model():
    print("Training model... please wait.")

    if not os.path.exists(DATA_FILE):
        print("Dataset not found at:", DATA_FILE)
        exit()

    # 1. Load Data
    df = pd.read_csv(DATA_FILE, encoding="latin-1")

    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # 2. Clean Data
    def clean_text(text):
        text = str(text).lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return text

    df['message'] = df['message'].apply(clean_text)

    # 3. Vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X = vectorizer.fit_transform(df['message'])
    y = df['label']

    # 4. Split & Train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    # 5. Evaluate
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Model Accuracy: {acc * 100:.2f}%")

    # 6. Save Model
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)

    with open(VECTORIZER_FILE, 'wb') as f:
        pickle.dump(vectorizer, f)

    print("Model trained and saved successfully.")
    return model, vectorizer


# ------------------ LOAD OR TRAIN ------------------

if os.path.exists(MODEL_FILE) and os.path.exists(VECTORIZER_FILE):
    print("Loading pre-trained model...")
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_FILE, 'rb') as f:
        vectorizer = pickle.load(f)
else:
    model, vectorizer = train_model()


# ------------------ HELPER FUNCTIONS ------------------

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text


def get_suspicious_keywords(text_vector, vectorizer, top_n=3):
    feature_names = vectorizer.get_feature_names_out()
    scores = text_vector.toarray()[0]

    word_score_pairs = list(zip(feature_names, scores))
    word_score_pairs = [pair for pair in word_score_pairs if pair[1] > 0]

    word_score_pairs.sort(key=lambda x: x[1], reverse=True)
    keywords = [word for word, score in word_score_pairs[:top_n]]

    return keywords


# ------------------ ROUTES ------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    message = request.form.get("message", "")

    if not message.strip():
        return render_template("index.html", prediction="Please enter a message.")

    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    confidence = max(probabilities) * 100
    keywords = get_suspicious_keywords(vectorized, vectorizer)

    if prediction == 1:
        result_label = "SPAM MESSAGE"
        if keywords:
            result_full = f"{result_label} | Confidence: {confidence:.1f}% | Triggers: {', '.join(keywords)}"
        else:
            result_full = f"{result_label} | Confidence: {confidence:.1f}%"
    else:
        result_full = f"NOT SPAM | Confidence: {confidence:.1f}%"

    return render_template("index.html", prediction=result_full)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    message = data.get("message", "")

    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    prediction = int(model.predict(vectorized)[0])
    confidence = float(max(model.predict_proba(vectorized)[0]) * 100)
    keywords = get_suspicious_keywords(vectorized, vectorizer)

    return jsonify({
        "is_spam": bool(prediction),
        "confidence": confidence,
        "keywords": keywords
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
