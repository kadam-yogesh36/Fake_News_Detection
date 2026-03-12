# Import Libraries
import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Load Dataset
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")


# Add Labels
fake["label"] = 0   # Fake News
true["label"] = 1   # Real News


# Combine datasets
data = pd.concat([fake, true], axis=0)

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)


# Text Cleaning Function
def clean_text(text):

    text = str(text)
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r"https?://\S+|www\.\S+", '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)

    return text


# Clean text column
data["text"] = data["text"].fillna("")
data["text"] = data["text"].apply(clean_text)


# Features and Labels
X = data["text"]
y = data["label"]


# Train Test Split
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)

xv_train = vectorizer.fit_transform(x_train)
xv_test = vectorizer.transform(x_test)


# Train Model
model = LogisticRegression(max_iter=1000)

model.fit(xv_train, y_train)


# Predictions
predictions = model.predict(xv_test)


# Accuracy
accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)


# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))


# Function to Test Custom News
def predict_news(news):

    news = clean_text(news)

    vector = vectorizer.transform([news])

    prediction = model.predict(vector)[0]

    if prediction == 0:
        return "Fake News ❌"
    else:
        return "Real News ✅"


# Test Example
test_news = "Scientists discovered aliens living on Mars"

result = predict_news(test_news)

print("\nTest News:", test_news)
print("Prediction:", result)