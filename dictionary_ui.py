"""Streamlit interface for comparing BST and B-Tree dictionary search."""
import hashlib
import pandas as pd
import streamlit as st

from dictionary_search import (BASELINE_OPTIONS, build_dictionaries,
    run_dictionary_experiments, tree_search)
from inverted_index import build_inverted_index, search
from preprocessing import preprocess_corpus


def reset_dictionary_state():
    for key in list(st.session_state):
        if key.startswith('dictionary_') and key not in {
                'dictionary_degree', 'dictionary_repetitions'}:
            del st.session_state[key]


def render_dictionary_search(documents):
    st.header('BST and B-Tree Dictionary Search')
    if not documents:
        reset_dictionary_state()
        st.info('Load documents first.')
        return
    applied = st.session_state.get('preprocessing_result')
    options = dict(applied['options']) if applied else dict(BASELINE_OPTIONS)
    if applied:
        st.write('Using the applied preprocessing configuration.')
    else:
        st.write('Baseline: lowercase, stop-word removal, hyphen splitting, retain numbers, no morphology.')
    st.dataframe(pd.DataFrame([{'Setting': k, 'Value': str(v)} for k,v in options.items()]), hide_index=True)
    with st.expander('Advanced B-tree settings'):
        degree = st.select_slider('B-Tree minimum degree', [2,4,8,16,32], value=8, key='dictionary_degree')
    digest = hashlib.sha256(repr(([(d['doc_id'],d['filename'],d['text']) for d in documents], options, degree)).encode()).hexdigest()
    if st.session_state.get('dictionary_signature') != digest:
        reset_dictionary_state()
        st.session_state.dictionary_signature = digest
    if st.button('Build BST and B-Tree', key='dictionary_build'):
        with st.spinner('Building dictionaries from current corpus...'):
            processed = preprocess_corpus(documents, **options)
            index_result = build_inverted_index(processed['documents'])
            st.session_state.dictionary_index = index_result
            st.session_state.dictionary_trees = build_dictionaries(index_result['index'], degree)
            st.session_state.dictionary_experiments = None
            st.session_state.dictionary_search_result = None
    built = st.session_state.get('dictionary_trees')
    if not built:
        st.info('Build the dictionaries to inspect this vocabulary.')
        return
    index = st.session_state.dictionary_index['index']
    bst, btree = built['bst'], built['btree']
    st.subheader('Vocabulary and structure statistics')
    st.metric('Vocabulary size', f'{len(index):,}')
    st.dataframe(pd.DataFrame([{**s, 'Construction ms':s['construction_ns']/1e6} for s in built['statistics']]), hide_index=True)
    st.success('Both structures validate and retain references to the original postings.')
    with st.expander('Advanced tree previews'):
        a,b=st.columns(2)
        with a:
            st.write('BST bounded breadth-first preview (30 nodes)')
            st.dataframe(pd.DataFrame(bst.preview(30)), hide_index=True)
        with b:
            st.write(f'B-Tree bounded preview (t={degree}, 30 nodes)')
            st.dataframe(pd.DataFrame(btree.preview(30)), hide_index=True)
    with st.form('dictionary_query_form'):
        query=st.text_input('Search terms', 'power converter')
        mode=st.radio('Boolean mode',['AND','OR'],horizontal=True)
        run=st.form_submit_button('Search both dictionaries')
    if run:
        reference=search(index,query,options,mode)
        results=[tree_search(t,query,options,mode) for t in (bst,btree)]
        if any(x['results'] != reference['results'] for x in results):
            st.error('Tree results or rankings differ from inverted-index retrieval.')
        else:
            st.session_state.dictionary_search_result=(query,mode,results)
    result=st.session_state.get('dictionary_search_result')
    if result:
        query,mode,results=result
        st.write('Original query:',query,'| mode:',mode)
        st.write('Processed terms:',results[0]['processed_query_terms'] or 'None')
        st.success('Both trees match the existing retrieval result IDs and ranking.')
        st.dataframe(pd.DataFrame([{'Method':name,'Retrieved':r['result_count'],'Comparisons':r['comparisons'],'Nodes visited':r['nodes_visited'],'Tree lookup (µs)':r['lookup_ns']/1e3,'Postings and ranking (ms)':r['processing_ns']/1e6,'End-to-end query (ms)':r['total_ns']/1e6} for name,r in zip(('BST','B-Tree'),results)]),hide_index=True)
        for name,r in zip(('BST','B-Tree'),results):
            with st.expander(f'Advanced {name} lookup paths and postings'):
                for item in r['lookups']:
                    st.write(item['term'], 'found:',item['found'],'DF:',len(item['postings'] or {}),'comparisons:',item['comparisons'],'visited:',item['nodes_visited'])
                    st.json(item['path'])
                    st.write('Postings:',sorted((item['postings'] or {}).items()))
                st.write('Ranked IDs:',r['document_ids'])
        docs={d['doc_id']:d for d in documents}
        st.dataframe(pd.DataFrame([{'Rank':n,'Document ID':i,'Filename':docs[i]['filename']} for n,i in enumerate(results[0]['document_ids'],1)]),hide_index=True)
    st.subheader('Automated experiments')
    repetitions=st.select_slider('Measurements per query and method',[100,200],value=100,key='dictionary_repetitions')
    if st.button('Run All Dictionary Experiments',key='dictionary_run_all'):
        progress=st.progress(0.0)
        with st.spinner('Measuring 15 queries and B-Tree degrees 2, 4, 8, 16 and 32...'):
            st.session_state.dictionary_experiments=run_dictionary_experiments(index,options,degree,repetitions,3,progress=lambda i,n:progress.progress(i/n))
    experiment=st.session_state.get('dictionary_experiments')
    if experiment:
        rows=pd.DataFrame(experiment['queries'])
        construction=pd.DataFrame(experiment['construction'])
        st.write('Queries:',15,'| repetitions/query/method:',experiment['repetitions'],'| construction repetitions:',experiment['construction_repetitions'])
        st.dataframe(rows,hide_index=True)
        aggregate=rows.groupby('method',as_index=False).agg(lookup_median_ns=('lookup_median_ns','mean'),total_median_ns=('total_median_ns','mean'),lookup_mean_ns=('lookup_mean_ns','mean'),comparisons=('comparisons','mean'))
        st.subheader('Aggregate query timings')
        st.caption('Tree lookup measures traversal. Postings processing and ranking follow lookup. End-to-end also includes query preprocessing.')
        timings = aggregate.assign(**{'Tree lookup (µs)': aggregate.lookup_median_ns / 1e3,
                                     'End-to-end query (µs)': aggregate.total_median_ns / 1e3})
        st.dataframe(timings[['method', 'Tree lookup (µs)', 'End-to-end query (µs)', 'comparisons']], hide_index=True)
        st.bar_chart(timings,x='method',y=['Tree lookup (µs)','End-to-end query (µs)'])
        with st.expander('Advanced degree sensitivity'):
            degrees=construction[construction.method!='BST']
            st.subheader('B-Tree degree comparison'); st.dataframe(construction,hide_index=True)
            st.markdown('**Tree height by minimum degree**')
            st.line_chart(degrees,x='minimum_degree',y='height')
            st.markdown('**Node count by minimum degree**')
            st.line_chart(degrees,x='minimum_degree',y='node_count')
            st.bar_chart(degrees,x='minimum_degree',y=['construction_median_ns'])
            st.bar_chart(rows[rows.method!='BST'].groupby('method',as_index=False).lookup_median_ns.mean(),x='method',y='lookup_median_ns')
        st.subheader('Measured inferences and limits')
        for item in experiment['inferences']: st.write(item)
        st.success('Every measured result and ranking matched inverted-index retrieval.')
        st.download_button('Download query experiments CSV',rows.to_csv(index=False),'dictionary_experiments.csv','text/csv')
        st.download_button('Download construction and degree CSV',construction.to_csv(index=False),'dictionary_construction.csv','text/csv')
