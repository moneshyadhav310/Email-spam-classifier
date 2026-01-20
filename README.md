# Email-spam-classifier
The Email Spam Classifier is a machine learning–based application that automatically classifies emails as Spam or Ham (Not Spam) using Natural Language Processing (NLP) techniques. The project processes email text from a CSV 
# Spam Email Detection with Extra Features (CSV Input)

import pandas as pd
import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------
# Load CSV file (FIXED)
# ----------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")

# If your CSV has extra columns, keep only needed ones
df = df.iloc[:, :2]
df.columns = ["label", "message"]

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# ----------------------------
# Text Cleaning
# ----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\W", " ", text)
    return text

df["message"] = df["message"].apply(clean_text)

# ----------------------------
# Feature Extraction
# ----------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["message"])
y = df["label"]

# ----------------------------
# Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# Train Model
# ----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# ----------------------------
# Predictions
# ----------------------------
predictions = model.predict(X_test)

# ----------------------------
# Accuracy
# ----------------------------
print("Accuracy:", accuracy_score(y_test, predictions))

# ----------------------------
# Classification Report
# ----------------------------
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# ----------------------------
# Confusion Matrix
# ----------------------------
cm = confusion_matrix(y_test, predictions)
print("\nConfusion Matrix:")
print(cm)

# ----------------------------
# Spam Keyword Importance
# ----------------------------

# feature_names = vectorizer.get_feature_names_out()
# spam_words = model.feature_log_prob_[1]

# top_spam_words = np.argsort(spam_words)[-10:]

# print("\nTop Spam Keywords:")
# for i in top_spam_words:
#     print(feature_names[i])

# ----------------------------
# Real-Time Email Prediction
# ----------------------------
def predict_email(text):
    text = clean_text(text)
    vector = vectorizer.transform([text])
    result = model.predict(vector)[0]
    return "SPAM" if result == 1 else "HAM"

# Example
email = "Win free cash prize now"
