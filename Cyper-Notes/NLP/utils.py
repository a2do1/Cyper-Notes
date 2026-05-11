import pandas as pd
import re
import numpy as np
import math
from collections import Counter

import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

ps = PorterStemmer()
STOP_WORDS = set(stopwords.words('english'))


# =============================================================
# Text Cleaning
# =============================================================

def clean_text(text):
    """
    Lowercase, remove non-alpha characters, stem, and drop stopwords.
    """
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in STOP_WORDS]
    return ' '.join(words)


# =============================================================
# TF-IDF Vectoriser – implemented from scratch
# =============================================================
# Theory:
#   TF(t, d)  = count of term t in doc d  /  total terms in d
#   IDF(t)    = log((N+1) / (df(t)+1)) + 1   (smoothed, scikit-learn style)
#               N = number of documents, df(t) = docs containing t
#   TF-IDF(t, d) = TF(t, d) * IDF(t)
#
#   Each row is L2-normalised so doc length does not bias results.
#
# Steps in fit_transform():
#   1. Tokenise all documents, count document frequency per term.
#   2. Keep only the top `max_features` terms (by document frequency).
#   3. Compute smoothed IDF for each vocabulary term.
#   4. For each doc compute TF per vocab term, multiply by IDF.
#   5. L2-normalise each row.
#
# transform() reuses the stored vocabulary and IDF (steps 4-5 only).
# =============================================================

class TfidfVectorizer:
    def __init__(self, max_features=3000):
        self.max_features = max_features
        self.vocabulary_ = {}   # term -> column index
        self.idf_ = None        # ndarray of IDF values, shape (vocab_size,)

    def fit_transform(self, documents):
        """
        Fit on documents and return TF-IDF matrix.

        Parameters
        ----------
        documents : list[str]

        Returns
        -------
        X : ndarray, shape (n_docs, max_features)
        """
        # Step 1: Tokenise
        tokenised = [doc.split() for doc in documents]
        N = len(tokenised)

        # Document frequency: how many docs contain each term
        df_counts = Counter()
        for tokens in tokenised:
            df_counts.update(set(tokens))

        # Step 2: Keep top max_features terms by doc frequency
        top_terms = [t for t, _ in df_counts.most_common(self.max_features)]
        self.vocabulary_ = {term: idx for idx, term in enumerate(top_terms)}

        # Step 3: Smoothed IDF
        self.idf_ = np.array([
            math.log((N + 1) / (df_counts[t] + 1)) + 1.0
            for t in top_terms
        ])

        # Steps 4-5
        return self._build_matrix(tokenised)

    def transform(self, documents):
        """
        Transform new documents using the fitted vocabulary & IDF.

        Parameters
        ----------
        documents : list[str]

        Returns
        -------
        X : ndarray, shape (n_docs, max_features)
        """
        tokenised = [doc.split() for doc in documents]
        return self._build_matrix(tokenised)

    def _build_matrix(self, tokenised):
        """Compute TF-IDF matrix (shared by fit_transform and transform)."""
        n_docs  = len(tokenised)
        n_vocab = len(self.vocabulary_)
        X = np.zeros((n_docs, n_vocab), dtype=np.float64)

        for i, tokens in enumerate(tokenised):
            if not tokens:
                continue

            # Step 4: Term frequency then TF-IDF
            token_counts = Counter(tokens)
            total = len(tokens)
            for term, count in token_counts.items():
                if term in self.vocabulary_:
                    j  = self.vocabulary_[term]
                    tf = count / total
                    X[i, j] = tf * self.idf_[j]

            # Step 5: L2 normalisation
            norm = np.linalg.norm(X[i])
            if norm > 0:
                X[i] /= norm

        return X


# =============================================================
# Data Loading
# =============================================================

def load_data():
    """
    Load spam.csv, clean text, vectorise with scratch TF-IDF.

    Returns
    -------
    X     : ndarray          – (n_samples, n_features)
    y     : Series           – (n_samples,) integer labels
    tfidf : TfidfVectorizer  – fitted vectoriser for inference
    df    : DataFrame        – raw data (used by random message button)
    """
    df = pd.read_csv("spam.csv", sep='\t', names=['label', 'text'])

    # Map string labels to integers
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Clean every message
    df['cleaned'] = df['text'].apply(clean_text)

    # TF-IDF (from scratch)
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['cleaned'].tolist())
    y = df['label']

    return X, y, tfidf, df
