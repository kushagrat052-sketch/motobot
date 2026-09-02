"""
Text preprocessing module for tokenization, lemmatization, and normalization.
"""
import re
from typing import List
import nltk
from nltk.stem import WordNetLemmatizer

# Initialize dependencies silently
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)


class TextPreprocessor:
    """Preprocesses raw queries into normalized lemmatized tokens."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()

    def __call__(self, text: str) -> List[str]:
        # Strip non-alphanumeric characters while preserving meaningful spaces
        clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        tokens = nltk.word_tokenize(clean_text)
        return [self.lemmatizer.lemmatize(token) for token in tokens if len(token) > 1]