"""Relevance-based evaluation of preprocessing configurations."""
from statistics import mean


def preprocessing_configurations():
    """Return independent copies of the eight experimental configurations."""
    base = dict(lowercase=True, stopword_removal=True, hyphen_mode='split',
                numeric_removal=False, morphology='none')
    return [
        ('E01', 'Baseline', dict(base, lowercase=False, stopword_removal=False, hyphen_mode='preserve')),
        ('E02', 'Lowercase', dict(base, stopword_removal=False, hyphen_mode='preserve')),
        ('E03', 'Stop-word removal', dict(base, hyphen_mode='preserve')),
        ('E04', 'Hyphen splitting', dict(base)),
        ('E05', 'Porter stemming', dict(base, morphology='stemming')),
        ('E06', 'WordNet lemmatization', dict(base, morphology='lemmatization')),
        ('E07', 'Hyphen merging', dict(base, hyphen_mode='merge')),
        ('E08', 'Numerical removal', dict(base, numeric_removal=True)),
    ]


POOL_QUERY_IDS = ('Q01', 'Q03', 'Q04', 'Q05', 'Q06', 'Q07', 'Q08', 'Q10', 'Q11', 'Q15')


def build_pools(documents, queries, mode='AND', depth=10, repetitions=3):
    """Freeze top-ranked results and benchmark the same runs."""
    from statistics import median
    from preprocessing import preprocess_corpus
    from inverted_index import build_inverted_index, search

    if mode not in ('AND', 'OR') or depth < 10 or repetitions < 1:
        raise ValueError('Require AND or OR, depth at least ten, and positive repetitions.')
    runs, performance = [], []
    for code, name, options in preprocessing_configurations():
        samples = []
        frozen = None
        for iteration in range(repetitions + 1):
            processed = preprocess_corpus(documents, **options)
            built = build_inverted_index(processed['documents'])
            results = [search(built['index'], q['query'], options, mode) for q in queries]
            ranking = [dict(configuration=code, query_id=q['query_id'],
                            tokens=r['query_tokens'], retrieved_count=r['result_count'],
                            ids=r['document_ids'][:depth]) for q, r in zip(queries, results)]
            if frozen is not None and frozen != ranking:
                raise ValueError('Repeated retrieval produced different results.')
            frozen = ranking
            if iteration:
                samples.append(dict(preprocessing_s=processed['processing_time'],
                                    indexing_s=built['construction_time'],
                                    query_preprocessing_ms=mean(r['preprocessing_time'] for r in results)*1000,
                                    retrieval_ms=mean(r['retrieval_time'] for r in results)*1000))
        runs.extend(frozen)
        performance.append(dict(configuration=code, name=name, tokens=built['total_tokens'],
                                vocabulary=built['vocabulary_size'], postings=built['total_postings'],
                                **{key: median(s[key] for s in samples) for key in samples[0]}))
    for row in performance:
        for baseline, reference in [('E01', performance[0]), ('E04', performance[3])]:
            size = reference['vocabulary']
            row[f'reduction_vs_{baseline}_pct'] = 100*(1-row['vocabulary']/size) if size else None
    return runs, performance


def pool_membership(runs):
    pools = {}
    for run in runs:
        pool = pools.setdefault(run['query_id'], {})
        for rank, doc_id in enumerate(dict.fromkeys(run['ids']), 1):
            pool.setdefault(str(doc_id), {})[run['configuration']] = rank
    return pools


def pooled_metrics(ranked, judgments):
    ranked = list(dict.fromkeys(map(str, ranked)))[:10]
    if any(doc not in judgments for doc in ranked):
        raise ValueError('Unjudged result within the cutoff.')
    relevant = sum(label == 'Relevant' for label in judgments.values())
    ranks = [rank for rank, doc in enumerate(ranked, 1) if judgments[doc] == 'Relevant']
    hits = len(ranks)
    precision = hits / 10
    recall = hits / relevant if relevant else None
    return dict(p5=sum(rank <= 5 for rank in ranks)/5, p10=precision, recall10=recall,
                f1_10=2*hits/(10+relevant) if relevant else None,
                ap10=sum(i/rank for i, rank in enumerate(ranks, 1))/relevant if relevant else None,
                rr10=1/ranks[0] if ranks else 0, hits=hits)


def score_pools(runs, pools, judgments):
    if any(set(judgments.get(q, {})) != set(pool) for q, pool in pools.items()):
        raise ValueError('Complete all pooled judgments before scoring.')
    details = []
    for run in runs:
        labels = judgments.get(run['query_id'], {})
        details.append(dict(**run, ranked_labels=[labels.get(str(doc)) for doc in run['ids']],
                            **pooled_metrics(run['ids'], labels)))
    summary = []
    for code, name, _ in preprocessing_configurations():
        rows = [row for row in details if row['configuration'] == code]
        result = dict(configuration=code, name=name, queries=len(rows), coverage=1.0)
        for metric, label in [('p5','p5'), ('p10','p10'), ('recall10','recall10'),
                              ('f1_10','f1_10'), ('ap10','map10'), ('rr10','mrr10')]:
            values = [row[metric] for row in rows if row[metric] is not None]
            result[label] = mean(values) if values else None
            result[label + '_queries'] = len(values)
        summary.append(result)
    return summary, details
