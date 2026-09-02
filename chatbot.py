import json
import random
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download required tokenization and lemmatization dictionaries
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)

class MotoBotNLP:
    def __init__(self, intents_filepath="intents.json"):
        with open(intents_filepath, "r", encoding="utf-8") as f:
            self.intents = json.load(f)["intents"]

        self.lemmatizer = WordNetLemmatizer()
        self.vectorizer = TfidfVectorizer(tokenizer=self._preprocess, stop_words='english')
        self.model = LogisticRegression(max_iter=300)
        self._train_model()

    def _preprocess(self, text: str):
        tokens = nltk.word_tokenize(text.lower())
        return [self.lemmatizer.lemmatize(token) for token in tokens if token.isalnum()]

    def _train_model(self):
        corpus = []
        labels = []
        for intent in self.intents:
            for pattern in intent["patterns"]:
                corpus.append(pattern)
                labels.append(intent["tag"])

        X = self.vectorizer.fit_transform(corpus)
        self.model.fit(X, labels)

    def get_response(self, user_text: str, confidence_cutoff: float = 0.22) -> str:
        if not user_text.strip():
            return "Please type a question or describe a motorcycle issue."

        X_input = self.vectorizer.transform([user_text])
        probabilities = self.model.predict_proba(X_input)[0]
        max_prob = max(probabilities)
        predicted_tag = self.model.classes_[probabilities.argmax()]

        if max_prob < confidence_cutoff:
            return (
                "I'm not fully certain about that symptom. Try asking about engine oil, "
                "tire pressure, chain maintenance, battery checks, or cafe racer mods."
            )

        for intent in self.intents:
            if intent["tag"] == predicted_tag:
                return random.choice(intent["responses"])

        return "Could you rephrase your question with specific bike symptoms?"

if __name__ == "__main__":
    bot = MotoBotNLP()
    print("MotoBot CLI initialized. Type 'quit' to exit.\n")
    while True:
        query = input("You: ")
        if query.lower() in ["quit", "exit"]:
            print("Bot: Ride safe!")
            break
        print("Bot:", bot.get_response(query))