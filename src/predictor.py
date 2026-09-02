"""
Inference engine: Loads pre-compiled artifacts and provides confidence-bounded intent inference.
"""
import json
import os
import random
from typing import Dict, Tuple
from joblib import load

class MotoBotInference:
    def __init__(self, models_dir: str = "models", data_path: str = "data/intents.json"):
        self.vectorizer = load(os.path.join(models_dir, "vectorizer.joblib"))
        self.classifier = load(os.path.join(models_dir, "classifier.joblib"))
        
        with open(data_path, "r", encoding="utf-8") as f:
            self.intents_data = json.load(f)["intents"]
            
        self.responses_map: Dict[str, list] = {
            item["tag"]: item["responses"] for item in self.intents_data
        }

    def predict(self, text: str, threshold: float = 0.28) -> Tuple[str, float, str]:
        """
        Infers intent and returns (intent_tag, confidence_probability, response_text).
        """
        if not text.strip():
            return "empty", 0.0, "Please enter a valid motorcycle symptom or engineering query."

        X_input = self.vectorizer.transform([text])
        probabilities = self.classifier.predict_proba(X_input)[0]
        max_idx = probabilities.argmax()
        confidence = float(probabilities[max_idx])
        tag = self.classifier.classes_[max_idx]

        if confidence < threshold:
            fallback = (
                "Query out of domain or insufficient diagnostic confidence. "
                "Specify keywords regarding battery, chain slack, engine oil, or cafe racer geometry."
            )
            return "unknown", confidence, fallback

        response = random.choice(self.responses_map.get(tag, ["Acknowledged."]))
        return tag, confidence, response