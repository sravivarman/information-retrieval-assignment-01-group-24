
from collections import Counter, defaultdict
from time import perf_counter

from preprocessing import preprocess_text


def build_inverted_index(processed_documents):
    """Construct an inverted index from processed documents."""

    start = perf_counter()

    index = defaultdict(dict)

    total_tokens = 0

    for document in processed_documents:

        doc_id = document["doc_id"]
        tokens = document["tokens"]

        total_tokens += len(tokens)

        frequencies = Counter(tokens)

        for term, frequency in frequencies.items():

            index[term][doc_id] = frequency

    index = dict(index)

    total_postings = sum(
        len(postings)
        for postings in index.values()
    )

    return {
        "index": index,
        "document_count": len(processed_documents),
        "vocabulary_size": len(index),
        "total_tokens": total_tokens,
        "total_postings": total_postings,
        "construction_time": perf_counter() - start
    }


def get_postings(index, term):
    """Return the postings list for a term."""

    return index.get(term, {})


def term_frequency(index, term, doc_id):
    """Count occurrences of a term in one document."""

    return get_postings(
        index,
        term
    ).get(doc_id, 0)


def get_dictionary(index):
    """Return the vocabulary in alphabetical order."""

    return sorted(index.keys())


def inspect_term(index, term):
    """Return detailed information about a term."""

    postings = get_postings(index, term)

    return {
        "term": term,
        "document_frequency": len(postings),
        "collection_frequency": sum(
            postings.values()
        ),
        "postings": [
            {
                "Document ID": doc_id,
                "Term Frequency": frequency
            }
            for doc_id, frequency
            in sorted(postings.items())
        ]
    }


def prepare_query(query, preprocessing_options):
    """Apply the same preprocessing used for documents."""

    return preprocess_text(
        query,
        **preprocessing_options
    )


def retrieve_documents(index, query_tokens, mode="AND"):
    """Perform Boolean AND or OR document retrieval."""

    mode = mode.upper()

    if mode not in {"AND", "OR"}:

        raise ValueError(
            f"Unsupported retrieval mode: {mode}"
        )

    start = perf_counter()

    # Remove repeated query terms while preserving order.
    unique_terms = list(dict.fromkeys(query_tokens))

    if not unique_terms:

        return {
            "query_tokens": [],
            "document_ids": [],
            "results": [],
            "result_count": 0,
            "term_postings": [],
            "mode": mode,
            "retrieval_time": perf_counter() - start
        }

    posting_sets = []

    term_postings = []

    for term in unique_terms:

        postings = get_postings(index, term)

        posting_sets.append(set(postings))

        term_postings.append({
            "Term": term,
            "Document Frequency": len(postings),
            "Collection Frequency": sum(
                postings.values()
            ),
            "Postings List": sorted(postings)
        })

    if mode == "AND":

        # Process smaller postings lists first.
        posting_sets.sort(key=len)

        matched_ids = posting_sets[0].copy()

        for postings in posting_sets[1:]:

            matched_ids.intersection_update(postings)

            if not matched_ids:
                break

    else:

        matched_ids = set().union(*posting_sets)

    results = []

    for doc_id in matched_ids:

        matched_terms = [
            term
            for term in unique_terms
            if doc_id in get_postings(index, term)
        ]

        total_frequency = sum(
            term_frequency(index, term, doc_id)
            for term in matched_terms
        )

        results.append({
            "Document ID": doc_id,
            "Matched Terms": matched_terms,
            "Matched Term Count": len(matched_terms),
            "Total Term Frequency": total_frequency
        })

    # Deterministic ordering using term coverage,
    # total term frequency and document ID.
    results.sort(
        key=lambda result: (
            -result["Matched Term Count"],
            -result["Total Term Frequency"],
            result["Document ID"]
        )
    )

    return {
        "query_tokens": unique_terms,
        "document_ids": [
            result["Document ID"]
            for result in results
        ],
        "results": results,
        "result_count": len(results),
        "term_postings": term_postings,
        "mode": mode,
        "retrieval_time": perf_counter() - start
    }


def search(index, query, preprocessing_options, mode="AND"):
    """Preprocess a query and retrieve matching documents."""

    start = perf_counter()

    query_tokens = prepare_query(
        query,
        preprocessing_options
    )

    preprocessing_time = perf_counter() - start

    result = retrieve_documents(
        index,
        query_tokens,
        mode
    )

    result["original_query"] = query

    result["preprocessing_time"] = preprocessing_time

    result["total_search_time"] = (
        perf_counter() - start
    )

    return result
