
import re
import unicodedata

from collections import Counter
from functools import lru_cache
from time import perf_counter

from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer


HYPHEN_PATTERN = r"[-\u2010\u2011\u2013]"

TOKEN_PATTERN = re.compile(
    r"\w+(?:[-\u2010\u2011\u2013]\w+)*"
)

STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def normalize_unicode(text):
    """Normalize Unicode characters and ligatures."""
    return unicodedata.normalize("NFKC", text)


def tokenize(text):
    """Extract words, numbers and hyphenated terms."""
    text = normalize_unicode(text)
    return TOKEN_PATTERN.findall(text)


def lowercase_tokens(tokens):
    """Convert tokens to lowercase."""
    return [token.lower() for token in tokens]


@lru_cache(maxsize=1)
def get_stopwords():
    """Load and cache English stop words."""
    return frozenset(stopwords.words("english"))


def remove_stopwords(tokens):
    """Remove common English stop words."""
    words = get_stopwords()

    return [
        token for token in tokens
        if token.lower() not in words
    ]


def handle_hyphens(tokens, mode="preserve"):
    """Preserve, split or merge hyphenated tokens."""

    if mode == "preserve":
        return list(tokens)

    if mode == "split":
        return [
            part
            for token in tokens
            for part in re.split(HYPHEN_PATTERN, token)
            if part
        ]

    if mode == "merge":
        return [
            re.sub(HYPHEN_PATTERN, "", token)
            for token in tokens
        ]

    raise ValueError(f"Unknown hyphen mode: {mode}")


def remove_numeric_tokens(tokens):
    """Remove tokens consisting entirely of numbers."""
    return [
        token for token in tokens
        if not token.isnumeric()
    ]


@lru_cache(maxsize=200000)
def stem_token(token):
    """Apply Porter stemming to an individual token."""
    if token.isalpha():
        return STEMMER.stem(
            token,
            to_lowercase=False
        )

    return token


@lru_cache(maxsize=200000)
def lemmatize_token(token):
    """Apply WordNet lemmatization using a POS heuristic."""

    if not token.isalpha():
        return token

    for pos in (
        wordnet.NOUN,
        wordnet.VERB,
        wordnet.ADJ,
        wordnet.ADV
    ):
        lemma = LEMMATIZER.lemmatize(token, pos=pos)

        if lemma != token:
            return lemma

    return token


def apply_morphology(tokens, method="none"):
    """Apply the selected morphological normalization."""

    if method == "none":
        return list(tokens)

    if method == "stemming":
        return [stem_token(token) for token in tokens]

    if method == "lemmatization":
        return [
            lemmatize_token(token)
            for token in tokens
        ]

    raise ValueError(
        f"Unknown morphology method: {method}"
    )


def preprocess_text(
    text,
    lowercase=True,
    stopword_removal=True,
    hyphen_mode="preserve",
    numeric_removal=False,
    morphology="none"
):
    """Execute the configurable preprocessing pipeline."""

    tokens = tokenize(text)

    if lowercase:
        tokens = lowercase_tokens(tokens)

    tokens = handle_hyphens(tokens, hyphen_mode)

    if stopword_removal:
        tokens = remove_stopwords(tokens)

    if numeric_removal:
        tokens = remove_numeric_tokens(tokens)

    tokens = apply_morphology(tokens, morphology)

    return tokens


def preprocessing_trace(
    text,
    lowercase=True,
    stopword_removal=True,
    hyphen_mode="preserve",
    numeric_removal=False,
    morphology="none"
):
    """Expose intermediate preprocessing stages."""

    stages = {}

    tokens = tokenize(text)
    stages["Tokenization"] = list(tokens)

    if lowercase:
        tokens = lowercase_tokens(tokens)
        stages["Lowercase"] = list(tokens)

    tokens = handle_hyphens(tokens, hyphen_mode)
    stages["Hyphen Handling"] = list(tokens)

    if stopword_removal:
        tokens = remove_stopwords(tokens)
        stages["Stop-word Removal"] = list(tokens)

    if numeric_removal:
        tokens = remove_numeric_tokens(tokens)
        stages["Numeric Token Removal"] = list(tokens)

    if morphology != "none":
        tokens = apply_morphology(tokens, morphology)
        stages[morphology.capitalize()] = list(tokens)

    return stages


def preprocess_corpus(documents, **options):
    """Preprocess all documents and calculate corpus statistics."""

    start = perf_counter()

    processed_documents = []

    original_frequencies = Counter()
    processed_frequencies = Counter()

    document_statistics = []

    for document in documents:

        original_tokens = tokenize(document["text"])

        processed_tokens = preprocess_text(
            document["text"],
            **options
        )

        original_frequencies.update(original_tokens)
        processed_frequencies.update(processed_tokens)

        processed_documents.append({
            "doc_id": document["doc_id"],
            "filename": document["filename"],
            "tokens": processed_tokens
        })

        document_statistics.append({
            "Document ID": document["doc_id"],
            "Filename": document["filename"],
            "Original Tokens": len(original_tokens),
            "Processed Tokens": len(processed_tokens),
            "Original Vocabulary": len(set(original_tokens)),
            "Processed Vocabulary": len(set(processed_tokens))
        })

    original_count = sum(original_frequencies.values())
    processed_count = sum(processed_frequencies.values())

    original_vocabulary = len(original_frequencies)
    processed_vocabulary = len(processed_frequencies)

    token_reduction = (
        (1 - processed_count / original_count) * 100
        if original_count else 0
    )

    vocabulary_reduction = (
        (1 - processed_vocabulary / original_vocabulary) * 100
        if original_vocabulary else 0
    )

    return {
        "documents": processed_documents,
        "document_statistics": document_statistics,
        "original_tokens": original_count,
        "processed_tokens": processed_count,
        "original_vocabulary": original_vocabulary,
        "processed_vocabulary": processed_vocabulary,
        "token_reduction": token_reduction,
        "vocabulary_reduction": vocabulary_reduction,
        "original_frequencies": original_frequencies,
        "processed_frequencies": processed_frequencies,
        "processing_time": perf_counter() - start,
        "options": dict(options)
    }
