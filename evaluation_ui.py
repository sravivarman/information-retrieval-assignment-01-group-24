"""Streamlit relevance assessment and evaluation interface."""
import hashlib
import json
import re
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

QUERIES = [
    ('Q01', 'artificial neural networks', 'Documents explaining neural network concepts, architectures or applications.'),
    ('Q02', 'fuzzy logic applications', 'Documents explaining practical applications of fuzzy logic.'),
    ('Q03', 'induction motor', 'Documents substantially discussing induction motors.'),
    ('Q04', 'synchronous machines', 'Documents substantially discussing synchronous generators or motors.'),
    ('Q05', 'lithium ion batteries', 'Documents explaining lithium-ion battery technology or performance.'),
    ('Q06', 'DC DC converters', 'Documents explaining DC-to-DC conversion or converter design.'),
    ('Q07', 'power electronic converters', 'Documents substantially discussing power electronic conversion.'),
    ('Q08', 'grid-forming inverters', 'Documents explaining grid-forming inverter design, control or performance.'),
    ('Q09', 'microgrid control', 'Documents discussing control strategies for microgrids.'),
    ('Q10', 'voltage stability', 'Documents discussing power-system voltage stability.'),
    ('Q11', 'renewable energy generation', 'Documents discussing or reporting renewable electricity generation.'),
    ('Q12', 'electricity generation capacity', 'Documents reporting or discussing installed electricity generation capacity.'),
    ('Q13', 'optimal power flow', 'Documents explaining optimal power flow models or solutions.'),
    ('Q14', 'economic load dispatch', 'Documents explaining economic dispatch of generating units.'),
    ('Q15', '50 Hz frequency', 'Documents substantively discussing 50 Hz electrical frequency or operation.'),
]


def collection_signature(documents):
    h = hashlib.sha256()
    for d in sorted(documents, key=lambda d: d['doc_id']):
        h.update(json.dumps([d['doc_id'], d['filename'], d['text']], ensure_ascii=False).encode('utf-8'))
    return h.hexdigest()


BUNDLED_POOL_PATH = Path(__file__).resolve().parent / 'pooled_evaluation.json'
LOCAL_POOL_PATH = BUNDLED_POOL_PATH.with_name('pooled_evaluation.local.json')
APPROVED_POOL_SHA256 = '4669677c26dfe0f0adcd33fd17c243f76e33b4c70af648cf5d34891c0ae73063'


def pool_protocol(query_ids, mode='AND', depth=10):
    from evaluation import preprocessing_configurations

    selected = set(query_ids)
    queries = [dict(query_id=qid, query=text, need=need)
               for qid, text, need in QUERIES if qid in selected]
    if (not queries or selected != {q['query_id'] for q in queries}
            or mode not in ('AND', 'OR') or type(depth) is not int or not 10 <= depth <= 65):
        raise ValueError('Invalid experiment protocol.')
    return dict(queries=queries, mode=mode, depth=depth, cutoff=10, repetitions=3,
                configurations=[list(config) for config in preprocessing_configurations()])


def decode_pool(raw, signature, ids):
    from evaluation import pool_membership

    data = json.loads(raw)
    if data['version'] != 1 or data['signature'] != signature:
        raise ValueError('Unsupported schema or mismatched collection.')
    protocol = data['protocol']
    qids = [q['query_id'] for q in protocol['queries']]
    if protocol != pool_protocol(qids, protocol['mode'], protocol['depth']):
        raise ValueError('Unsupported protocol or changed query definitions.')
    expected = {(q, config[0]) for q in qids for config in protocol['configurations']}
    seen = set()
    for run in data['runs']:
        key = run['query_id'], run['configuration']
        ranked = run['ids']
        if (key not in expected or key in seen or not isinstance(ranked, list)
                or any(type(doc) is not int or doc not in ids for doc in ranked)
                or len(set(ranked)) != len(ranked)
                or type(run['retrieved_count']) is not int
                or not 0 <= run['retrieved_count'] <= len(ids)
                or len(ranked) != min(protocol['depth'], run['retrieved_count'])
                or not isinstance(run['tokens'], list)
                or any(not isinstance(token, str) for token in run['tokens'])):
            raise ValueError('Invalid frozen ranking.')
        seen.add(key)
    if seen != expected or data['pools'] != pool_membership(data['runs']):
        raise ValueError('Pool provenance does not match the frozen rankings.')
    for qid, labels in data['judgments'].items():
        if qid not in data['pools'] or any(
            doc not in data['pools'][qid] or label not in ('Relevant', 'Not relevant')
            for doc, label in labels.items()
        ):
            raise ValueError('Invalid pooled judgment.')
    performance = data.get('performance', [])
    codes = tuple(code for code, _, _ in protocol['configurations'])
    if (not isinstance(performance, list)
            or any(not isinstance(row, dict) or row.get('configuration') not in codes
                   for row in performance)):
        # Keep valid rankings and judgments restorable even if optional timings are damaged.
        data.pop('performance', None)
    return data


def save_pool(data, path=None):
    path = LOCAL_POOL_PATH if path is None else path
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         delete=False) as handle:
            temporary = handle.name
            json.dump(data, handle, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def pool_csv(label, rows):
    st.download_button(label, pd.DataFrame(rows).to_csv(index=False),
                       label.lower().replace(' ', '_') + '.csv', 'text/csv')


def render_pooled_evaluation(documents, *, use_bundled=False):
    import platform
    from itertools import combinations
    from evaluation import POOL_QUERY_IDS, build_pools, pool_membership, score_pools

    st.header('Pooled Retrieval Evaluation')
    if not documents:
        st.info('Load documents first.')
        return
    signature = collection_signature(documents)
    docmap = {d['doc_id']: d for d in documents}
    state = st.session_state
    if state.get('pool_signature') != signature:
        state.pool_signature = signature
        state.pool_data = None
        state.pool_bundle_restored = False
        if use_bundled and BUNDLED_POOL_PATH.is_file():
            try:
                raw = BUNDLED_POOL_PATH.read_bytes()
                if hashlib.sha256(raw).hexdigest() != APPROVED_POOL_SHA256:
                    raise ValueError('Approved checksum does not match.')
                bundled = decode_pool(raw, signature, docmap)
                if bundled['protocol'] != pool_protocol(POOL_QUERY_IDS):
                    raise ValueError('Bundled evaluation protocol does not match.')
                state.pool_data = bundled
                state.pool_bundle_restored = True
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                st.warning(f'Bundled relevance assessment could not be restored: {exc}')
    data = state.pool_data
    with st.expander('Start or restore an experiment', expanded=data is None):
        with st.expander('Advanced protocol settings'):
            custom = st.checkbox('Configure a new experiment')
            qids = st.multiselect('Queries', [q[0] for q in QUERIES],
                                  default=list(POOL_QUERY_IDS)) if custom else POOL_QUERY_IDS
            mode = st.radio('Pool retrieval mode', ['AND', 'OR']) if custom else 'AND'
            depth = st.number_input('Pool depth', 10, 65, 10) if custom else 10
        st.caption('Default protocol uses ten queries, AND, pool depth 10, cutoff 10, and E01–E08.')
        replace = st.checkbox('Replace the active session experiment (export it first to keep a copy)')
        if st.button('Generate relevance pools', disabled=data is not None and not replace):
            try:
                protocol = pool_protocol(qids, mode, depth)
                with st.spinner('Building and timing all eight configurations…'):
                    runs, performance = build_pools(documents, protocol['queries'], mode, depth)
                state.pool_data = data = dict(version=1, signature=signature, protocol=protocol,
                    runs=runs, pools=pool_membership(runs), judgments={}, performance=performance,
                    environment=platform.platform(), python=platform.python_version())
                state.pool_bundle_restored = False
            except ValueError as exc:
                st.error(str(exc))
        upload = st.file_uploader('Pooled assessment JSON', type=['json'])
        if st.button('Restore pooled assessment', disabled=data is not None and not replace):
            try:
                path = LOCAL_POOL_PATH if LOCAL_POOL_PATH.exists() else BUNDLED_POOL_PATH
                raw = upload.getvalue() if upload else path.read_bytes()
                state.pool_data = data = decode_pool(raw, signature, docmap)
                state.pool_bundle_restored = False
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                st.error(f'Could not restore assessment: {exc}')
    if data is None:
        return
    if state.pool_bundle_restored:
        st.success('Bundled relevance assessment restored automatically.')
    pools, judgments, runs = data['pools'], data['judgments'], data['runs']
    protocol = data['protocol']
    total = sum(map(len, pools.values()))
    assessed = sum(map(len, judgments.values()))
    st.subheader('Benchmark protocol')
    st.write(f"{len(documents)} documents · {len(pools)} queries · "
             f"{len(protocol['configurations'])} configurations · {len(runs)} rankings")
    st.caption(f"{protocol['mode']} retrieval · Pool depth {protocol['depth']} · Cutoff {protocol['cutoff']}")
    relevant_total = sum(label == 'Relevant' for labels in judgments.values() for label in labels.values())
    st.write(f'{relevant_total} relevant · {assessed-relevant_total} not relevant · {total-assessed} unjudged')
    with st.expander('Full preprocessing settings'):
        st.caption('The configuration name identifies its distinguishing operation.')
        st.dataframe([dict(Configuration=code, Operation=name, **options)
                      for code, name, options in protocol['configurations']], hide_index=True)
    baseline = len(pools)*len(documents)
    st.caption(f'{baseline-total} fewer assessments than full collection ({1-total/baseline:.1%} reduction). '
               f'{sum(not r["ids"] for r in runs)} empty ranked lists and '
               f'{sum(not p for p in pools.values())} empty pools.')
    st.progress(assessed/total if total else 1.0, text=f'{assessed}/{total} pooled documents assessed')
    with st.expander('Pool statistics and provenance'):
        st.dataframe([dict(query=q, pool_size=len(pool)) for q, pool in pools.items()])
        st.dataframe([dict(query=r['query_id'], configuration=r['configuration'],
                           retrieved=r['retrieved_count'], pooled=len(r['ids'])) for r in runs])
        with st.expander('Advanced overlap diagnostics'):
            overlap = []
            for q in pools:
                lists = {r['configuration']: set(r['ids']) for r in runs if r['query_id'] == q}
                for left, right in combinations(lists, 2):
                    intersection = lists[left] & lists[right]
                    union = lists[left] | lists[right]
                    overlap.append(dict(query=q, left=left, right=right, shared=len(intersection),
                                        jaccard=len(intersection)/len(union) if union else None))
            st.dataframe(overlap)
        pool_csv('Download pool provenance', [dict(query=q, document=doc, configuration=code,
                 rank=rank, mode=protocol['mode'], depth=protocol['depth'])
                 for q, pool in pools.items() for doc, sources in pool.items()
                 for code, rank in sources.items()])

    definitions = {q['query_id']: q for q in protocol['queries']}
    qid = st.selectbox('Pooled query', list(definitions))
    st.write(f"{qid} · {definitions[qid]['query']}")
    st.write(definitions[qid]['need'])
    pool = pools[qid]
    labels = judgments.setdefault(qid, {})
    relevant = sum(label == 'Relevant' for label in labels.values())
    percent = len(labels)/len(pool) if pool else 1
    st.caption(f'{len(pool)} pooled · {len(labels)} assessed · {relevant} relevant · '
               f'{len(labels)-relevant} not relevant · {len(pool)-len(labels)} unjudged · {percent:.0%} complete')
    scope = st.radio('Pooled document filter', ['All', 'Unjudged', 'Relevant', 'Not relevant'],
                     key='pool_scope')
    visible = [doc for doc in sorted(pool, key=int)
               if scope == 'All' or labels.get(doc, 'Unjudged') == scope]
    nav = f'pool_nav_{signature[:12]}_{qid}'
    if visible:
        if state.get(nav) not in visible:
            state[nav] = visible[0]

        def move(delta):
            position = visible.index(state[nav])
            state[nav] = visible[max(0, min(len(visible)-1, position+delta))]

        def next_unjudged():
            state.pool_scope = 'Unjudged'
            state[nav] = next(doc for doc in sorted(pool, key=int) if doc not in labels)

        st.button('Next unjudged pooled document', on_click=next_unjudged,
                  disabled=len(labels) == len(pool))
        left, right = st.columns(2)
        left.button('Previous pooled document', on_click=move, args=(-1,))
        right.button('Next pooled document', on_click=move, args=(1,))
        doc = st.selectbox('Pooled document', visible, key=nav,
                           format_func=lambda item: docmap[int(item)]['filename'])
        record = docmap[int(doc)]
        st.write(f"{record['filename']} · {record.get('category', '')} · {record.get('format', '')}")
        st.text(record['text'][:1500])
        pattern = re.compile('|'.join(re.escape(t) for t in definitions[qid]['query'].split()),
                             re.IGNORECASE)
        from itertools import islice
        for match in islice(pattern.finditer(record['text']), 8):
            st.text(record['text'][max(0, match.start()-80):match.start()] + ' >>> ' +
                    match.group() + ' <<< ' + record['text'][match.end():match.end()+80])
        with st.expander('Complete extracted text'):
            st.text_area('Pooled document text', record['text'], disabled=True, key=f'pool_text_{doc}')
        for column, label in zip(st.columns(3), ['Relevant', 'Not relevant', 'Clear judgment']):
            if column.button(label, key=f'pool_mark_{label}'):
                if label == 'Clear judgment':
                    labels.pop(doc, None)
                else:
                    labels[doc] = label
                st.rerun()
    else:
        st.info('No pooled documents match this filter.')

    st.download_button('Download pooled assessment JSON', json.dumps(data, indent=2),
                       'pooled_evaluation.json', 'application/json')
    overwrite = st.checkbox('Confirm replacement of the existing local pooled save')
    if st.button('Save pooled progress', disabled=LOCAL_POOL_PATH.exists() and not overwrite):
        try:
            save_pool(data)
            st.success('Pooled assessment saved.')
        except OSError as exc:
            st.error(str(exc))
    pool_csv('Download pooled judgments', [dict(query=q, document=doc,
             judgment=judgments.get(q, {}).get(doc, 'Unjudged'))
             for q, pool in pools.items() for doc in pool])

    st.subheader('Preprocessing and performance')
    st.caption(f"Python {data.get('python', 'unknown')} · {data.get('environment', 'unknown')}. "
               'One excluded warm-up per configuration, then three runs with caches retained. '
               'Query timings are medians of run-level query means.')
    st.dataframe(data.get('performance', []))
    pool_csv('Download performance measurements', data.get('performance', []))
    labels = {'p5': 'Mean Precision@5', 'p10': 'Mean Precision@10',
              'recall10': 'Mean Pool-relative Recall@10', 'f1_10': 'Mean Pool-relative F1@10',
              'map10': 'Pool-relative MAP@10', 'mrr10': 'MRR@10'}
    complete = assessed == total
    if st.checkbox('Show pooled effectiveness evaluation', disabled=not complete) and complete:
        try:
            summary, details = score_pools(runs, pools, judgments)
        except ValueError as exc:
            st.error(str(exc))
        else:
            zero = [q for q in pools if 'Relevant' not in judgments.get(q, {}).values()]
            st.caption('Zero-relevant pools: ' + (', '.join(zero) if zero else 'none'))
            st.subheader('Effectiveness by configuration')
            st.caption(f'Recall and AP/MAP use judged relevant documents in the shared depth-{protocol["depth"]} pools. '
                       f'Effectiveness is evaluated at rank {protocol["cutoff"]}.')
            shown = pd.DataFrame(summary).rename(columns=labels)
            st.dataframe(shown, hide_index=True, column_config={
                label: st.column_config.NumberColumn(format='%.4f') for label in labels.values()
            })
            st.markdown('**Pool-relative MAP@10 by configuration**')
            st.bar_chart(shown.dropna(subset=['Pool-relative MAP@10']), x='configuration', y='Pool-relative MAP@10')
            defined = [row for row in summary if row['map10'] is not None]
            if defined:
                best = max(row['map10'] for row in defined)
                leaders = ', '.join(row['configuration'] for row in defined if abs(best-row['map10']) <= 1e-12)
                st.caption(f'Highest pool-relative MAP@10 in this assessment: {leaders} ({best:.4f}).')
            st.subheader('Query-level effectiveness')
            query_filter = st.selectbox('Filter query results', ['All queries', *definitions])
            detail_labels = {'p5': 'Precision@5', 'p10': 'Precision@10', 'recall10': 'Pool-relative Recall@10',
                             'f1_10': 'Pool-relative F1@10', 'ap10': 'Pool-relative AP@10', 'rr10': 'Reciprocal Rank@10'}
            visible = [dict(query=definitions[row['query_id']]['query'], **row) for row in details
                       if query_filter == 'All queries' or row['query_id'] == query_filter]
            st.dataframe(pd.DataFrame(visible).rename(columns=detail_labels), hide_index=True, height=360,
                         column_config={label: st.column_config.NumberColumn(format='%.4f')
                                        for label in detail_labels.values()})
            pool_csv('Download pooled effectiveness', summary)
            pool_csv('Download pooled query results', details)
    st.subheader('Stemming versus lemmatization')
    st.caption('E04: no morphology · E05: Porter stemming · E06: WordNet lemmatization. WordNet uses heuristic part-of-speech selection. Vocabulary compression and retrieval effectiveness measure different outcomes.')
    codes = {'E04', 'E05', 'E06'}
    morphology = [row for row in data.get('performance', []) if row['configuration'] in codes]
    if complete and 'summary' in locals():
        metrics = {row['configuration']: row for row in summary}
        morphology = [dict(row, **{k: v for k, v in metrics[row['configuration']].items()
                                  if k not in row}) for row in morphology]
        st.dataframe(pd.DataFrame([row for row in details if row['configuration'] in codes])
                     .pivot(index='query_id', columns='configuration',
                            values=['p5', 'p10', 'recall10', 'f1_10', 'ap10', 'rr10']))
    morphology_view = pd.DataFrame(morphology).rename(columns=dict(
        labels, vocabulary='Vocabulary size', postings='Document postings',
        reduction_vs_E04_pct='Vocabulary reduction vs E04 (%)', preprocessing_s='Corpus preprocessing (s)',
        indexing_s='Index construction (s)', query_preprocessing_ms='Query preprocessing (ms)',
        retrieval_ms='Retrieval (ms)'))
    if 'Document postings' in morphology_view:
        baseline = morphology_view.loc[morphology_view.configuration == 'E04', 'Document postings']
        if not baseline.empty and baseline.iloc[0] > 0:
            morphology_view['Posting reduction vs E04 (%)'] = (
                100 * (1 - morphology_view['Document postings'] / baseline.iloc[0]))
    st.dataframe(morphology_view, hide_index=True, column_config={
        label: st.column_config.NumberColumn(format='%.4f') for label in labels.values()
    })
    pool_csv('Download morphology comparison', morphology)
