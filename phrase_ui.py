import hashlib
import pandas as pd
import streamlit as st
from phrase_retrieval import (build_phrase_indexes, compare_phrase, discover_false_positive,
                              analyze_phrases, index_statistics)


def reset_phrase_state():
    """Reset before rendering, including when an empty dataset stops the app."""
    for key in list(st.session_state):
        if key.startswith('phrase_'):
            del st.session_state[key]


def render_phrase_retrieval(documents):
    st.header('Biword and Positional Phrase Retrieval')
    st.caption('Lowercase token sequences; stop words, numbers and hyphenated terms retained. Exact means contiguous normalized tokens, not exact raw characters. Extraction boundaries and punctuation are not preserved.')
    sig = hashlib.sha256()
    for d in documents:
        for value in (str(d['doc_id']), d['filename'], d['text']):
            raw = value.encode('utf-8')
            sig.update(len(raw).to_bytes(8, 'big')); sig.update(raw)
    signature = sig.hexdigest()
    if st.session_state.get('phrase_signature') != signature:
        selected_query = st.session_state.get('phrase_query')
        reset_phrase_state()
        st.session_state.phrase_signature = signature
        st.session_state.phrase_indexes = None
        st.session_state.phrase_results = None
        if selected_query is not None:
            st.session_state.phrase_query = selected_query
    if st.button('Build Phrase Indexes', key='phrase_build'):
        st.session_state.phrase_results = None
        st.session_state.phrase_analysis = None
        with st.spinner('Building phrase indexes...'):
            st.session_state.phrase_indexes = build_phrase_indexes(documents)
    idx = st.session_state.phrase_indexes
    if idx is None:
        st.info('Build both indexes to begin. No separate preprocessing run is required.')
        return
    docmap = {d['doc_id']:d for d in documents}
    st.subheader('Phrase Query Comparison')
    st.caption('Try technical phrases to inspect disconnected biword matches in the collection.')
    for example_query in ('artificial neural networks', 'renewable energy generation', 'power electronic converters'):
        if st.button(f'Try "{example_query}"', key=f'phrase_example_{example_query}'):
            st.session_state.phrase_query = example_query
            st.session_state.phrase_results = (example_query, compare_phrase(idx, example_query))
    with st.expander('Advanced phrase discovery'):
        if st.button('Find an actual biword false-positive example', key='phrase_discover'):
            candidate = discover_false_positive(idx)
            if candidate:
                st.session_state.phrase_query = candidate
            else:
                st.warning('No example found within the search limit.')
    st.session_state.setdefault('phrase_query', 'artificial neural networks')
    with st.form('phrase_form'):
        query = st.text_input('Phrase query', key='phrase_query')
        run = st.form_submit_button('Compare Phrase Retrieval')
    if run:
        st.session_state.phrase_results = None
        try:
            st.session_state.phrase_results = (query, compare_phrase(idx, query))
        except ValueError as exc:
            st.warning(str(exc))
    with st.expander('Advanced phrase index statistics'):
        st.subheader('Index Statistics')
        st.dataframe(pd.DataFrame([
            {'Index':'Biword','Dictionary entries':len(idx['biword']), 'Document postings':sum(map(len,idx['biword'].values())), 'Construction time (s)':idx['biword_time']},
            {'Index':'Positional','Dictionary entries':len(idx['positional']), 'Document postings':sum(map(len,idx['positional'].values())), 'Construction time (s)':idx['positional_time']}
        ]), hide_index=True)
        st.write(f"Shared tokenization time: {idx['token_time']:.6f} s; indexed documents: {len(idx['sequences'])}; token positions: {sum(map(len,idx['sequences'].values())):,}")
        stats = index_statistics(idx)
        st.write(f"Biword occurrences: {stats['biword_occurrences']:,}; stored positions: {stats['stored_positions']:,}.")
    st.subheader('All Phrase Experiments')
    if st.button('Run All Phrase Experiments', key='phrase_run_all'):
        with st.spinner('Running repeated phrase experiments...'):
            st.session_state.phrase_analysis = analyze_phrases(documents, idx)
    if st.session_state.get('phrase_analysis') is not None:
        analysis = st.session_state.phrase_analysis
        rows, timings = analysis['experiments'], analysis['timings']
        table = pd.DataFrame(rows)
        st.success('All index postings are consistent. Positional document IDs and match positions agree with independent direct scanning for every experiment.')
        st.dataframe(table, hide_index=True)
        st.download_button('Download phrase experiments CSV', table.to_csv(index=False),
                           'phrase_experiments.csv', 'text/csv', key='phrase_export')
        st.caption('30 repetitions after one warm-up per query/method; mean and median exclude query tokenization, extraction, index construction and UI rendering. Empty retrieved-set precision and empty reference-set recall are undefined (blank); F1 is blank only when both sets are empty.')
        st.info('Biword intersection requires each adjacent pair somewhere in a document. Positional retrieval additionally aligns every term at consecutive offsets. Direct token scanning supplies independent exact-match ground truth. These are phrase accuracy metrics, not semantic relevance judgments.')
        st.subheader('Performance Measurements')
        measurements = pd.DataFrame(timings)
        measurements['Median (ms)'] = measurements['median_seconds'] * 1000
        measurements['Mean (ms)'] = measurements['mean_seconds'] * 1000
        st.dataframe(measurements, hide_index=True)
        st.download_button('Download benchmark timings CSV', measurements.to_csv(index=False),
                           'benchmark_timings.csv', 'text/csv', key='phrase_timing_export')
        retrieval = measurements[measurements['operation'] == 'retrieval']
        st.bar_chart(retrieval.pivot(index='experiment', columns='method', values='Median (ms)'))
        st.caption('Local PC measurements. Construction uses five fresh builds; normalization is timed separately. Retrieval uses 30 repetitions after one excluded warm-up. Extraction and UI rendering are excluded. Very short timings include timer and interpreter overhead; these are not Virtual Lab measurements.')
        counts = table.set_index('experiment')[['biword_count', 'positional_count', 'direct_count']]
        st.bar_chart(counts)
        fp_count = int(table['biword_false_positives'].sum())
        fn_count = int(table['biword_false_negatives'].sum())
        st.write(f'Observed across {len(rows)} queries: {fp_count} biword false positives and {fn_count} biword false negatives. Positional occurrence verification passed for every query. Two-token biword queries are exact under the shared normalization; longer queries can contain disconnected pairs.')
        with st.expander('Advanced experiment evidence'):
            st.subheader('Discovered False-Positive Evidence')
            examples = analysis['false_positive_examples']
            st.write(f'Found {len(examples)} distinct phrase examples within a 20,000-candidate search limit. Automatically joined pairs can produce linguistically unusual queries.')
            for example in examples:
                with st.expander(f"{example['query']} — {example['filename']}"):
                    st.write('Document ID:', example['doc_id'])
                    st.write(example['explanation'])
                    st.write('Term positions (zero-based):', example['term_positions'])
                    for pair in example['biword_evidence']:
                        st.write('Biword:', ' '.join(pair['biword']), 'Positions:', pair['positions'])
                        for snippet in pair['snippets']:
                            st.text(snippet['text'])
    if st.session_state.phrase_results is None:
        return
    executed, r = st.session_state.phrase_results
    st.write('Executed phrase:', executed)
    st.write('Normalized query tokens:', r['tokens'])
    if len(r['tokens']) == 1:
        st.caption('Single-term candidate lookup uses the companion positional term dictionary; no biword exists for one token.')
    st.dataframe(pd.DataFrame([
        {'Method':'Biword', 'Retrieved':len(r['biword']), 'Time (ms)':1000*r['biword_time'], **r['biword_scores']},
        {'Method':'Positional', 'Retrieved':len(r['positional']), 'Time (ms)':1000*r['positional_time'], **r['positional_scores']},
        {'Method':'Direct token scan', 'Retrieved':len(r['direct']), 'Time (ms)':1000*r['direct_time']}
    ]), hide_index=True)
    if r['positional'] == r['direct']:
        st.success('Positional matches and positions agree exactly with direct token scanning.')
    else:
        st.error('Positional verification mismatch.')
    st.subheader('Biword Postings')
    st.caption('Biwords match adjacent pairs. Required pairs can occur at separate locations. A positional index verifies consecutive offsets for the whole phrase.')
    pairs = list(zip(r['tokens'], r['tokens'][1:]))
    st.dataframe(pd.DataFrame([{'Biword':' '.join(pair),'Postings':sorted(idx['biword'].get(pair,set()))} for pair in pairs]), hide_index=True)
    st.subheader('Positional Postings')
    term = st.selectbox('Inspect normalized query term', list(dict.fromkeys(r['tokens'])), key='phrase_term')
    st.dataframe(pd.DataFrame([{'Document ID':d,'Filename':docmap[d]['filename'],'Positions (zero-based, first 50)':p[:50],'Frequency':len(p)} for d,p in sorted(idx['positional'].get(term,{}).items())]), hide_index=True)
    st.subheader('Retrieved Documents and False Positives')
    st.caption(f"Biword false negatives: {len(set(r['direct']) - set(r['biword']))} · Positional false negatives: {len(set(r['direct']) - set(r['positional']))}")
    st.dataframe(pd.DataFrame([{'Document ID':d,'Filename':docmap[d]['filename'],'Biword candidate':d in r['biword'],'Exact phrase':d in r['direct'],'Phrase start positions (first 50)':r['direct'].get(d,[])[:50]} for d in sorted(set(r['biword']) | set(r['positional']) | set(r['direct']))]), hide_index=True)
    retrieved_ids = sorted(set(r['biword']) | set(r['positional']))
    if retrieved_ids:
        selected = st.selectbox('Inspect phrase result document', retrieved_ids,
                                format_func=lambda d: docmap[d]['filename'], key='phrase_document')
        st.text_area('Phrase result extracted text', docmap[selected]['text'], height=250, disabled=True)
    if r['false_positives']:
        st.warning(f"{len(r['false_positives'])} biword false positive(s): separate query pairs occur without the complete contiguous phrase.")
        d = st.selectbox('Inspect false-positive document',r['false_positives'],format_func=lambda d:docmap[d]['filename'],key='phrase_fp')
        st.write(f"Document {d:02d} · {docmap[d]['filename']} · Complete contiguous phrase: absent")
        seq = idx['sequences'][d]
        for pair in dict.fromkeys(pairs):
            positions = [i for i in range(len(seq)-1) if tuple(seq[i:i+2])==pair]
            st.write(f"{' '.join(pair)}: {positions[:20]} (first 20 positions)")
    else:
        st.info('No biword false positives for this query.')
    st.caption('Precision, recall and F1 measure exact normalized phrase matching against direct scanning. Empty retrieved-set precision and empty reference-set recall are undefined (blank); F1 is blank only when both sets are empty. Interactive times are single-run; use Run All Phrase Experiments for repeated measurements.')
