"""Character k-grams and tolerant retrieval over existing inverted postings."""
from collections import defaultdict
from fnmatch import fnmatchcase
import re
from statistics import median
from time import perf_counter_ns

from inverted_index import prepare_query, retrieve_documents
from preprocessing import normalize_unicode


def kgrams(term, k=3):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not term:
        return set()
    padded = "$" + term + "$"
    return {padded[i:i+k] for i in range(len(padded)-k+1)}


class KGramIndex:
    def __init__(self, postings, k=3):
        kgrams("", k)
        start = perf_counter_ns()
        self.k = k
        self.postings = postings
        self.grams = defaultdict(set)
        self.lengths = defaultdict(set)
        for term in postings:
            self.lengths[len(term)].add(term)
            for gram in kgrams(term, k):
                self.grams[gram].add(term)
        self.construction_ns = perf_counter_ns() - start

    def candidates(self, grams, *, require_all=True):
        lists = [self.grams.get(gram, set()) for gram in set(grams)]
        if not lists:
            return set(self.postings) if require_all else set()
        if not require_all:
            return set().union(*lists)
        lists.sort(key=len)
        return lists[0].intersection(*lists[1:])

    def statistics(self):
        sizes = [len(terms) for terms in self.grams.values()]
        return dict(k=self.k, vocabulary=len(self.postings), distinct_grams=len(sizes),
                    associations=sum(sizes), construction_ns=self.construction_ns,
                    average=sum(sizes)/len(sizes) if sizes else 0,
                    maximum=max(sizes, default=0))


def jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def wildcard_match(term, pattern):
    # Escape glob character classes so only * and ? have special meaning.
    return fnmatchcase(term, pattern.replace("[", "[[]"))


def expand(index, pattern):
    if not pattern:
        return [], []
    if "*" not in pattern and "?" not in pattern:
        terms = [pattern] if pattern in index.postings else []
        return terms, terms
    fragments = re.split(r"[*?]", "$" + pattern + "$")
    grams = {fragment[i:i+index.k] for fragment in fragments
             for i in range(len(fragment)-index.k+1)}
    candidates = sorted(index.candidates(grams))
    return candidates, [term for term in candidates if wildcard_match(term, pattern)]


def wildcard_search(index, query, options, mode="AND"):
    if mode not in {"AND", "OR"}:
        raise ValueError("Expected AND or OR")
    patterns = []
    for token in normalize_unicode(query).split():
        if "*" in token or "?" in token:
            patterns.append(token.lower() if options["lowercase"] else token)
        else:
            patterns.extend(prepare_query(token, options))
    expansions = []
    groups = []
    for pattern in dict.fromkeys(patterns):
        candidates, matches = expand(index, pattern)
        expansions.append(dict(pattern=pattern, candidates=candidates, matches=matches))
        # A wildcard represents one clause, whose alternatives are ORed.
        postings = defaultdict(int)
        for term in matches:
            for doc_id, count in index.postings[term].items():
                postings[doc_id] += count
        groups.append((pattern, postings))
    result = retrieve_documents(dict(groups), list(dict(groups)), mode)
    return dict(original=query, expansions=expansions, **result)


def edit_distance(left, right, limit=None):
    """Levenshtein distance, or limit+1 when outside the optional band."""
    if limit is None:
        limit = max(len(left), len(right))
    outside = limit + 1
    if abs(len(left)-len(right)) > limit:
        return outside
    previous = {j: j for j in range(min(len(right), limit)+1)}
    for i, char in enumerate(left, 1):
        current = {0: i} if i <= limit else {}
        for j in range(max(1, i-limit), min(len(right), i+limit)+1):
            current[j] = min(previous.get(j, outside)+1, current.get(j-1, outside)+1,
                             previous.get(j-1, outside)+(char != right[j-1]))
        previous = current
    return min(previous.get(len(right), outside), outside)


def spelling(index, term, distance):
    if distance < 0:
        raise ValueError("Edit distance must be nonnegative")
    grams = kgrams(term, index.k)
    eligible = set().union(*(index.lengths.get(n, ())
                            for n in range(max(1, len(term)-distance), len(term)+distance+1)))
    # An edit can destroy at most k distinct query grams, including at boundaries.
    candidates = (eligible & index.candidates(grams, require_all=False)
                  if len(grams) > index.k * distance else eligible)
    suggestions = []
    for candidate in candidates if term else ():
        edits = edit_distance(term, candidate, distance)
        if edits <= distance:
            postings = index.postings[candidate]
            suggestions.append(dict(term=candidate, distance=edits,
                                    similarity=jaccard(grams, kgrams(candidate, index.k)),
                                    collection_frequency=sum(postings.values()),
                                    document_frequency=len(postings)))
    suggestions.sort(key=lambda row: (row["distance"], -row["similarity"],
                                      -row["collection_frequency"], row["term"]))
    return dict(candidate_count=len(candidates) if term else 0, suggestions=suggestions)


WILDCARDS = ("comput*", "*verter", "trans*ion", "wom?n", "*electronic*",
             "p*w?r*", "a*", "??", "*net*work*", "zzqzxv*")
MISSPELLINGS = (("computr", 1), ("converer", 1), ("transmision", 1),
                ("electornic", 2), ("netwrok", 2), ("neurl", 1),
                ("renwble", 2), ("enrgy", 1), ("aii", 1), ("zzqzxvzzqz", 2))


def run_experiments(index, options, repetitions=3):
    def measure(operation):
        samples = []
        for _ in range(repetitions):
            start = perf_counter_ns()
            result = operation()
            samples.append(perf_counter_ns()-start)
        return result, median(samples)

    wildcards, corrections = [], []
    for pattern in WILDCARDS:
        result, elapsed = measure(lambda: wildcard_search(index, pattern, options))
        expansion = result["expansions"][0]
        expected = {term for term in index.postings if wildcard_match(term, expansion["pattern"])}
        if set(expansion["matches"]) != expected:
            raise ValueError(f"Wildcard mismatch for {pattern}")
        wildcards.append(dict(**expansion, candidate_count=len(expansion["candidates"]),
                              match_count=len(expected), documents=result["result_count"],
                              median_ns=elapsed))
    for original, distance in MISSPELLINGS:
        tokens = prepare_query(original, options)
        term = tokens[0] if len(tokens) == 1 else ""
        result, elapsed = measure(lambda: spelling(index, term, distance))
        expected = {candidate for candidate in index.postings
                    if term and edit_distance(term, candidate, distance) <= distance}
        if {row["term"] for row in result["suggestions"]} != expected:
            raise ValueError(f"Spelling recall mismatch for {original}")
        corrections.append(dict(original=original, term=term, distance=distance,
                                matches=len(expected), median_ns=elapsed, **result))
    return wildcards, corrections
