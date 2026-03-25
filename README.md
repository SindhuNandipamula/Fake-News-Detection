📰 Fake News Detection using Machine Learning

This project is a Fake News Detection System that classifies news articles as REAL or FAKE using Natural Language Processing (NLP) and Machine Learning techniques. The application also supports real-time prediction from news article URLs, making it practical and user-friendly.

🚀 Features
  🔍 Detects fake vs real news articles
  🌐 Accepts live news URLs as input
  🧠 Uses TF-IDF Vectorization for feature extraction
  🤖 Implements Multinomial Naïve Bayes model
  ⚡ Fast predictions with optimized preprocessing
  🎯 Displays model accuracy
  🖥️ Interactive UI using Streamlit
  🛠️ Tech Stack
        Python
        Pandas, NumPy
        Scikit-learn
        NLTK
        Newspaper3k (for web scraping)
        Streamlit
Workflow
    Data Collection (Fake & Real datasets)
    Data Preprocessing (cleaning, tokenization)
    Feature Extraction using TF-IDF
    Model Training (Naïve Bayes)
    Evaluation (Accuracy)
    Prediction (text / URL input)
    Deployment using Streamlit
Dataset
  Fake and Real News Dataset (Kaggle)
  Contains labeled news articles for training and testing
How to Run
 ** pip install -r requirements.txt
  streamlit run app.py**
Future Improvements
    Add deep learning models (LSTM, BERT)
    Improve accuracy with advanced preprocessing
    Deploy on cloud (Streamlit Cloud / AWS)
    Add multilingual support
🎯 Outcome
This project helps in reducing the spread of misinformation by automatically identifying fake news articles.
