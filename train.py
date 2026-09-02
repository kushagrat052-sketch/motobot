"""
Offline Model Training and Serialization Pipeline.
Generates vectorizer and classification artifacts into models/ directory.
"""
import json
import logging
import os
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.preprocessor import TextPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def train_and_export():
    intents_path = os.path.join("data", "intents.json")
    with open(intents_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    corpus = []
    labels = []
    for item in data["intents"]:
        for pattern in item["patterns"]:
            corpus.append(pattern)
            labels.append(item["tag"])

    logging.info(f"Loaded {len(corpus)} samples across {len(set(labels))} target classes.")

    # Feature extraction pipeline
    preprocessor = TextPreprocessor()
    vectorizer = TfidfVectorizer(
        tokenizer=preprocessor,
        token_pattern=None,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    
    X = vectorizer.fit_transform(corpus)
    y = labels

    # Model training with Stratified K-Fold cross validation check
    classifier = LogisticRegression(C=1.5, max_iter=500, random_state=42)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_val_score(classifier, X, y, cv=skf, scoring='accuracy')
    logging.info(f"3-Fold Stratified Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    classifier.fit(X, y)

    # Persist artifacts
    os.makedirs("models", exist_ok=True)
    dump(vectorizer, os.path.join("models", "vectorizer.joblib"))
    dump(classifier, os.path.join("models", "classifier.joblib"))
    logging.info("Model artifacts serialized to 'models/' successfully.")

if __name__ == "__main__":
    train_and_export()