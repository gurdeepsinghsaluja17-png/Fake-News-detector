# ==========================
# 📰 Fake News Detector
# ==========================

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords')
nltk.download('wordnet')

# Step 2: Load Dataset (Kaggle Fake News dataset)
# Make sure train.csv is in your working directory
df = pd.read_csv("/fake.csv,/true.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Step 3: Data Preprocessing
stop_words = stopwords.words('english')
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)          # remove text in brackets
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # remove links
    text = re.sub(r'<.*?>+', '', text)           # remove HTML tags
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)  # remove punctuation
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)        # remove numbers
    text = " ".join([lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words])
    return text

df['text'] = df['title'] + " " + df['author'].astype(str) + " " + df['text'].astype(str)
df['text'] = df['text'].apply(clean_text)

# Step 4: Features & Labels
X = df['text']
y = df['label']   # 0 = Real, 1 = Fake

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Convert Text to TF-IDF Features
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 7: Train Model (Logistic Regression)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Step 8: Predictions
y_pred = model.predict(X_test_tfidf)

# Step 9: Evaluation
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Step 10: Test on New Examples
def predict_news(news):
    news = clean_text(news)
    vectorized = vectorizer.transform([news])
    prediction = model.predict(vectorized)[0]
    return "Fake News ❌" if prediction == 1 else "Real News ✅"

print(predict_news("Breaking: Scientists discover water on Mars!"))
print(predict_news("Celebrity endorses miracle cure for all diseases!"))
