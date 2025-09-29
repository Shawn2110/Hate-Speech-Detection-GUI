import pandas as pd
import re
import nltk
import joblib
import os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

print("--- Starting Full Model Training ---")

if not os.path.exists('models'):
    os.makedirs('models')

print("Downloading NLTK resources...")
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = re.sub(r'(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)', ' ', text)
    text = text.lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

print("Loading and preprocessing data...")
df = pd.read_csv('labeled_data.csv')
df['processed_tweet'] = df['tweet'].apply(preprocess_text)
print("Data loading and preprocessing complete.")

X = df['processed_tweet']
y = df['class']

print("Performing TF-IDF vectorization on the full dataset...")
vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(X)
print("Vectorization complete.")


print("Training Logistic Regression model...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_tfidf, y)
print("Logistic Regression training complete.")

print("Training Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_tfidf, y)
print("Random Forest training complete.")

print("Training XGBoost model...")
xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X_tfidf, y)
print("XGBoost training complete.")

joblib.dump(vectorizer, 'models/vectorizer.pkl')
joblib.dump(lr_model, 'models/lr_model.pkl')
joblib.dump(rf_model, 'models/rf_model.pkl')
joblib.dump(xgb_model, 'models/xgb_model.pkl')

print("\n --- All three models and the vectorizer have been saved! ---")