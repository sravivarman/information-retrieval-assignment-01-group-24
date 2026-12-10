"""Biword and positional phrase retrieval over normalized token sequences."""
from collections import defaultdict
from time import perf_counter
from statistics import median, mean
from preprocessing import tokenize


def phrase_tokens(text):
    return [token.lower() for token in tokenize(text)]


def build_phrase_indexes(documents):
    start = perf_counter()
    sequences = {d['doc_id']: phrase_tokens(d['text']) for d in documents}
    token_time = perf_counter() - start
    start = perf_counter()
    biword = defaultdict(set)
    for doc_id, tokens in sequences.items():
        for pair in zip(tokens, tokens[1:]):
            biword[pair].add(doc_id)
    biword_time = perf_counter() - start
    start = perf_counter()
    positional = defaultdict(lambda: defaultdict(list))
    for doc_id, tokens in sequences.items():
        for pos, term in enumerate(tokens):
            positional[term][doc_id].append(pos)
    positional = {term: dict(postings) for term, postings in positional.items()}
    positional_time = perf_counter() - start
    return dict(biword= dict(biword), positional=positional, sequences=sequences,
                token_time=token_time, biword_time=biword_time, positional_time=positional_time)


def biword_search(index, tokens, term_index=None):
    """Intersect adjacent-pair document sets; single terms use positional postings.

    A pure biword dictionary cannot represent one-token documents, so callers
    must supply the companion term index for a single-term query.
    """
    if len(tokens) == 1:
        if term_index is None:
            raise ValueError('Single-term retrieval requires the companion term index.')
        return set(term_index.get(tokens[0], {}))
    if len(tokens) < 2:
        return set()
    sets = [index.get(pair, set()) for pair in zip(tokens, tokens[1:])]
    return set.intersection(*sets)


def positional_search(index, tokens):
    if not tokens:
        return {}
    postings = [index.get(term, {}) for term in tokens]
    candidates = set.intersection(*(set(p) for p in postings))
    result = {}
    for doc_id in candidates:
        starts = set(postings[0][doc_id])
        for offset, posting in enumerate(postings[1:], 1):
            starts.intersection_update(p-offset for p in posting[doc_id])
            if not starts:
                break
        if starts:
            result[doc_id] = sorted(starts)
    return result


def direct_search(sequences, tokens):
    if not tokens:
        return {}
    n = len(tokens)
    return {doc_id: positions for doc_id, seq in sequences.items()
            if (positions := [i for i, term in enumerate(seq)
                              if term == tokens[0] and seq[i:i+n] == tokens])}


def compare_phrase(indexes, query):
    tokens = phrase_tokens(query)
    if not tokens:
        raise ValueError('Enter at least one searchable token.')
    start = perf_counter()
    bi = biword_search(indexes['biword'], tokens, indexes['positional'])
    bt = perf_counter()-start
    start = perf_counter()
    pos = positional_search(indexes['positional'], tokens)
    pt = perf_counter()-start
    start = perf_counter()
    direct = direct_search(indexes['sequences'], tokens)
    dt = perf_counter()-start
    truth = set(direct)
    def scores(found):
        tp = len(found & truth)
        precision = tp/len(found) if found else None
        recall = tp/len(truth) if truth else None
        f1 = 2*tp/(len(found)+len(truth)) if found or truth else None
        return {'Precision': precision, 'Recall': recall, 'F1': f1,
                'False positives': len(found-truth), 'False negatives': len(truth-found)}
    return dict(tokens=tokens, biword=sorted(bi), positional=pos, direct=direct,
                false_positives=sorted(bi-truth), biword_time=bt, positional_time=pt,
                direct_time=dt, biword_scores=scores(bi), positional_scores=scores(set(pos)))


def discover_false_positive(indexes, limit=20000):
    """Return the first bounded, independently verified candidate, if any."""
    found = discover_false_positives(indexes, count=1, limit=limit)
    return found[0]['query'] if found else None


def discover_false_positives(indexes, count=3, limit=20000):
    """Deterministic bounded search of joined pairs within each document.

    The local triple set independently establishes absence, without using
    positional retrieval as ground truth. Return distinct phrase queries.
    """
    examples, seen, checked = [], set(), 0
    for doc_id, seq in indexes['sequences'].items():
        incoming, outgoing = defaultdict(set), defaultdict(set)
        triples = set(zip(seq, seq[1:], seq[2:]))
        for a, b in zip(seq, seq[1:]):
            if a.isalpha() and b.isalpha():
                incoming[b].add(a)
                outgoing[a].add(b)
        for b in sorted(incoming.keys() & outgoing.keys()):
            for a in sorted(incoming[b]):
                for c in sorted(outgoing[b]):
                    if checked >= limit:
                        return examples
                    checked += 1
                    triple = (a, b, c)
                    if triple not in triples and triple not in seen:
                        seen.add(triple)
                        examples.append({'query': ' '.join(triple), 'doc_id': doc_id,
                                         'candidates_checked': checked})
                        if len(examples) >= count:
                            return examples
    return examples


def false_positive_evidence(indexes, documents, example):
    """Store full term/pair positions plus raw extracted text evidence."""
    import unicodedata
    from preprocessing import TOKEN_PATTERN
    doc = next(d for d in documents if d['doc_id'] == example['doc_id'])
    tokens = phrase_tokens(example['query'])
    seq = indexes['sequences'][doc['doc_id']]
    normalized_text = unicodedata.normalize('NFKC', doc['text'])
    spans = list(TOKEN_PATTERN.finditer(normalized_text))
    pairs = []
    for pair in zip(tokens, tokens[1:]):
        positions = [i for i in range(len(seq)-1) if tuple(seq[i:i+2]) == pair]
        snippets = []
        for i in positions[:3]:
            start, end = spans[i].start(), spans[i+1].end()
            snippets.append({'position': i, 'text': normalized_text[max(0,start-100):end+100]})
        pairs.append({'biword': list(pair), 'positions': positions, 'snippets': snippets})
    return {**example, 'filename': doc['filename'], 'path': doc.get('path', doc['filename']),
            'term_positions': {t: indexes['positional'][t][doc['doc_id']] for t in dict.fromkeys(tokens)},
            'biword_evidence': pairs,
            'direct_phrase_positions': direct_search({doc['doc_id']: seq}, tokens).get(doc['doc_id'], []),
            'explanation': 'Each adjacent query pair occurs, but their start positions do not form the full contiguous sequence. Pair-set intersection admits this document; offset-aligned positional intersection rejects it.'}


def index_statistics(indexes):
    seqs = indexes['sequences']
    return {'document_count': len(seqs), 'phrase_token_count': sum(map(len, seqs.values())),
            'biword_vocabulary': len(indexes['biword']),
            'biword_postings': sum(map(len, indexes['biword'].values())),
            'biword_occurrences': sum(max(0, len(s)-1) for s in seqs.values()),
            'positional_vocabulary': len(indexes['positional']),
            'positional_postings': sum(map(len, indexes['positional'].values())),
            'stored_positions': sum(len(p) for ps in indexes['positional'].values() for p in ps.values()),
            'tokenization_seconds': indexes['token_time'],
            'biword_construction_seconds': indexes['biword_time'],
            'positional_construction_seconds': indexes['positional_time']}


def timed_call(function, repetitions=30):
    if repetitions < 1:
        raise ValueError('repetitions must be positive')
    function()  # warm up, excluded
    samples = []
    for _ in range(repetitions):
        start = perf_counter()
        function()
        samples.append(perf_counter()-start)
    return {'repetitions': repetitions, 'median_seconds': median(samples),
            'mean_seconds': mean(samples)}


EXPERIMENT_QUERIES = ['power electronic converters', 'artificial neural networks',
                      'lithium ion batteries', 'grid-forming inverter',
                      'renewable energy generation', 'power system', 'of the',
                      '50 Hz', 'xyznonexistent phrase']


def run_phrase_experiments(indexes, repetitions=30):
    import json
    discovered = discover_false_positives(indexes, count=1)
    queries = EXPERIMENT_QUERIES + ([discovered[0]['query']] if discovered else [])
    rows, timings = [], []
    for number, query in enumerate(queries, 1):
        result = compare_phrase(indexes, query)
        tokens = result['tokens']
        row = {'experiment': f'P{number:02}', 'query': query,
               'normalized_tokens': json.dumps(tokens),
               'query_biwords': json.dumps(list(zip(tokens, tokens[1:])))}
        for method in ('biword', 'positional', 'direct'):
            row[f'{method}_ids'] = json.dumps(sorted(result[method]))
            row[f'{method}_count'] = len(result[method])
        truth = set(result['direct'])
        for method in ('biword', 'positional'):
            found = set(result[method])
            row[f'{method}_false_positive_ids'] = json.dumps(sorted(found-truth))
            row[f'{method}_false_negative_ids'] = json.dumps(sorted(truth-found))
            for key, value in result[f'{method}_scores'].items():
                row[f'{method}_{key.lower().replace(" ", "_")}'] = value
        calls = {'biword': lambda: biword_search(indexes['biword'], tokens, indexes['positional']),
                 'positional': lambda: positional_search(indexes['positional'], tokens),
                 'direct': lambda: direct_search(indexes['sequences'], tokens)}
        for method, function in calls.items():
            timing = timed_call(function, repetitions)
            timings.append({'operation': 'retrieval', 'experiment': row['experiment'],
                            'method': method, **timing})
            for key, value in timing.items():
                row[f'{method}_{key}'] = value
        rows.append(row)
    return rows, timings


def validate_phrase_indexes(indexes):
    """Reconstruct postings from token sequences and check the full structures."""
    pairs, terms = defaultdict(set), defaultdict(dict)
    for doc_id, sequence in indexes['sequences'].items():
        local = defaultdict(list)
        for position, term in enumerate(sequence):
            local[term].append(position)
            if position + 1 < len(sequence):
                pairs[(term, sequence[position + 1])].add(doc_id)
        for term, positions in local.items():
            terms[term][doc_id] = positions
    if dict(pairs) != indexes['biword'] or dict(terms) != indexes['positional']:
        raise ValueError('Index postings do not agree with the document token sequences.')
    return index_statistics(indexes)


def benchmark_phrase_construction(documents, repetitions=5):
    """Measure fresh normalization and construction separately, without files."""
    if repetitions < 1:
        raise ValueError('repetitions must be positive')
    samples = defaultdict(list)
    for _ in range(repetitions):
        built = build_phrase_indexes(documents)
        for key in ('token_time', 'biword_time', 'positional_time'):
            samples[key].append(built[key])
        del built
    return [{'operation': 'normalization' if key == 'token_time' else 'construction',
             'experiment': '', 'method': key, 'repetitions': repetitions,
             'median_seconds': median(values), 'mean_seconds': mean(values)}
            for key, values in samples.items()]


def analyze_phrases(documents, indexes, repetitions=30, construction_repetitions=5):
    """One reusable analysis path for the application and tests; no disk writes."""
    stats = validate_phrase_indexes(indexes)
    examples = [false_positive_evidence(indexes, documents, example)
                for example in discover_false_positives(indexes, count=3)]
    rows, timings = run_phrase_experiments(indexes, repetitions)
    for row in rows:
        tokens = phrase_tokens(row['query'])
        if positional_search(indexes['positional'], tokens) != direct_search(indexes['sequences'], tokens):
            raise ValueError('Positional occurrence positions differ from direct scanning.')
    timings += benchmark_phrase_construction(documents, construction_repetitions)
    return {'statistics': stats, 'experiments': rows, 'timings': timings,
            'false_positive_examples': examples}
