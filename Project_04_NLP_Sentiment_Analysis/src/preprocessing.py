
import re
import nltk

from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# 1. Initialize preprocessing resources

stop_words = set(stopwords.words("english"))

# Preserve negation words because they are important for sentiment.
negation_words = {"not", "no", "nor", "never"}
stop_words = stop_words - negation_words

lemmatizer = WordNetLemmatizer()


# 2. Expand common negative contractions

CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "won't": "will not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "can't": "cannot"
}


# 3. Convert POS tags into WordNet POS categories

def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return "a"  # Adjective

    elif tag.startswith("V"):
        return "v"  # Verb

    elif tag.startswith("N"):
        return "n"  # Noun

    elif tag.startswith("R"):
        return "r"  # Adverb

    return "n"


# 4. POS-aware lemmatization

def lemmatize_review(review):

    tokens = review.split()

    tagged_words = pos_tag(tokens)

    lemmatized_words = [
        lemmatizer.lemmatize(
            word,
            pos=get_wordnet_pos(tag)
        )
        for word, tag in tagged_words
    ]

    return " ".join(lemmatized_words)


# 5. Complete text preprocessing function

def preprocess_review(review):

    if not isinstance(review, str):
        return ""

    # Remove HTML tags
    review = re.sub(r"<[^>]+>", " ", review)

    # Convert to lowercase
    review = review.lower()

    # Expand contractions
    for contraction, expansion in CONTRACTIONS.items():

        review = re.sub(
            r"\b" + re.escape(contraction) + r"\b",
            expansion,
            review
        )

    # Replace punctuation with spaces
    review = re.sub(r"[^\w\s]", " ", review)

    # Remove stopwords while preserving negations
    review = " ".join(
        word for word in review.split()
        if word not in stop_words
    )

    # Apply POS-aware lemmatization
    review = lemmatize_review(review)

    return review
