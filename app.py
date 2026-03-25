import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from newspaper import Article
import streamlit as st

# -------------------- TEXT CLEANING --------------------
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

# -------------------- MODEL TRAINING (CACHED) --------------------
@st.cache_resource
def train_model():
    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake["label"] = 0
    real["label"] = 1

    data = pd.concat([fake, real])
    data = data.sample(frac=1).reset_index(drop=True)

    data["text"] = data["text"].apply(clean_text)

    x = data["text"]
    y = data["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    model = MultinomialNB()
    model.fit(x_train_vec, y_train)

    accuracy = accuracy_score(y_test, model.predict(x_test_vec))

    return model, vectorizer, accuracy

model, vectorizer, accuracy = train_model()

# -------------------- ARTICLE EXTRACTION --------------------
def get_article(url):
    article = Article(url)
    article.download()
    article.parse()
    return article.title, article.text

# -------------------- PREDICTION --------------------
def predict_from_url(url):
    try:
        title, text = get_article(url)
        cleaned = clean_text(text)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)

        result = "REAL NEWS" if pred[0] == 1 else "FAKE NEWS"
        return title, result
    except Exception as e:
        return "Error", str(e)

# -------------------- STREAMLIT UI --------------------
st.title("📰 Fake News Detector")

st.write(f"Model Accuracy: {accuracy:.2f}")

url = st.text_input("Enter News URL")

if st.button("Check"):
    if url:
        with st.spinner("Analyzing..."):
            title, result = predict_from_url(url)

            st.subheader(title)
            st.success(result)
    else:
        st.warning("Please enter a URL")