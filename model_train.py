import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Simple dataset (replace later if needed)
emails = [
    "Verify your account immediately",
    "Meeting scheduled tomorrow",
    "Click here to reset your password",
    "Project discussion at 11 AM",
    "Urgent bank verification required",
    "Lunch plan today"
]

labels = [1, 0, 1, 0, 1, 0]  # 1=Phishing, 0=Legitimate

# Convert to DataFrame
df = pd.DataFrame({"text": emails, "label": labels})

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

# Train model
model = MultinomialNB()
model.fit(X, df["label"])

# Save model
pickle.dump(model, open("phishing_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model and vectorizer saved")
