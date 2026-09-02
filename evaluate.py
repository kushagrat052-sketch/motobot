"""
Empirical benchmarking script: Evaluates Logistic Regression, Linear SVM, and Naive Bayes.
Computes Precision, Recall, Macro F1, and exports a Confusion Matrix visual.
"""
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from src.preprocessor import TextPreprocessor

def benchmark():
    with open(os.path.join("data", "intents.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    X_raw, y = [], []
    for item in data["intents"]:
        for p in item["patterns"]:
            X_raw.append(p)
            y.append(item["tag"])

    preprocessor = TextPreprocessor()
    vectorizer = TfidfVectorizer(tokenizer=preprocessor, token_pattern=None, ngram_range=(1, 2))
    X = vectorizer.fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(C=1.5, max_iter=300),
        "Linear SVM": LinearSVC(C=1.0, dual=True, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5)
    }

    print("=" * 65)
    print(f"{'Classifier':<25} | {'Test Accuracy':<15} | {'Macro F1':<15}")
    print("=" * 65)

    best_model = None
    best_f1 = -1.0

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        report = classification_report(y_test, preds, output_dict=True, zero_division=0)
        acc = report["accuracy"]
        f1 = report["macro avg"]["f1-score"]
        print(f"{name:<25} | {acc:<15.4f} | {f1:<15.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = (name, clf)

    print("=" * 65)

    # Generate Confusion Matrix
    os.makedirs("assets", exist_ok=True)
    clf_name, clf = best_model
    y_preds = clf.predict(X_test)
    labels = sorted(list(set(y)))
    cm = confusion_matrix(y_test, y_preds, labels=labels)

    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {clf_name} (Hold-out Test Set)")
    plt.xlabel("Predicted Intent")
    plt.ylabel("Actual Intent")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    output_fig = os.path.join("assets", "confusion_matrix.png")
    plt.savefig(output_fig, dpi=300)
    print(f"\n[INFO] Confusion matrix successfully saved to {output_fig}")

if __name__ == "__main__":
    benchmark()