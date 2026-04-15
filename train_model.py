"""
train_model.py
Final Model (Balanced + N-grams)
"""

import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

nltk.download('stopwords')
nltk.download('wordnet')

# LOAD DATA
df = pd.read_csv("data/labeled_data.csv")
df = df[['tweet', 'class']]
df.columns = ['text', 'label']
df.dropna(inplace=True)

# BALANCE DATA
min_count = df['label'].value_counts().min()
df = df.groupby('label').sample(min_count, random_state=42)

# PREPROCESS
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return " ".join([
        lemmatizer.lemmatize(w) 
        for w in text.split() if w not in stop_words
    ])

df['cleaned'] = df['text'].apply(clean_text)

# TF-IDF (1–3 grams)
tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1,3))
X = tfidf.fit_transform(df['cleaned'])
y = df['label']

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MODEL
model = LinearSVC(class_weight='balanced')
model.fit(X_train, y_train)

# SAVE
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf.pkl", "wb"))

print("✅ Model trained & saved!")