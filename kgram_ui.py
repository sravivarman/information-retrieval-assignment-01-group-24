"""Integrated tolerant retrieval controls and experiment displays."""
import pandas as pd
import streamlit as st

from dictionary_search import BASELINE_OPTIONS
from evaluation_ui import collection_signature
from inverted_index import build_inverted_index, prepare_query, retrieve_documents
from kgram_index import KGramIndex, kgrams, run_experiments, spelling, wildcard_search
from preprocessing import preprocess_corpus


def show_rows(rows, label):
    if rows:
        data = pd.DataFrame(rows)
        st.dataframe(data.head(100), hide_index=True)
        if len(data) > 100:
            st.caption(f"Showing 100 of {len(data):,} rows. The CSV includes all rows.")
        st.download_button(label, data.to_csv(index=False), label.replace(" ", "_") + ".csv",
                           "text/csv")


def render_tolerant_retrieval(documents):
    st.header("Tolerant Retrieval")
    state = st.session_state
    if not documents:
        state.pop("tolerant_data", None)
        st.info("Load documents first.")
        return

    applied = state.get("preprocessing_result")
    options = applied["options"] if applied else BASELINE_OPTIONS
    st.caption("Using applied preprocessing." if applied else "Using baseline preprocessing.")
    with st.expander('Advanced k-gram settings'):
        k = st.selectbox("Gram length", [2, 3, 4, 5], index=1, key="tolerant_k")
    signature = (collection_signature(documents), tuple(sorted(options.items())), k)
    data = state.get("tolerant_data")
    if data and data["signature"] != signature:
        state.pop("tolerant_data")
        data = None

    st.subheader("K-gram Index Overview")
    if st.button("Build K-gram Index"):
        with st.spinner("Building character index…"):
            existing = state.get("inverted_index_result") if applied else None
            if existing is None:
                processed = applied if applied else preprocess_corpus(documents, **options)
                existing = build_inverted_index(processed["documents"])
            data = dict(signature=signature, index=KGramIndex(existing["index"], k))
            state["tolerant_data"] = data
    if data is None:
        return
    index = data["index"]
    with st.expander('Advanced k-gram inspection'):
        st.dataframe(pd.DataFrame([index.statistics()]), hide_index=True)
        example = st.text_input("Inspect vocabulary term", value="converter")
        terms = prepare_query(example, options)
        for term in terms:
            st.write(term, sorted(kgrams(term, k)))
        grams = st.text_input("Inspect grams (space separated)", value="con")
        if grams.split():
            candidates = index.candidates(grams.split())
            st.write(f"{len(candidates):,} candidates", sorted(candidates)[:100])

    st.subheader("Wildcard Retrieval")
    st.caption("Try comput*, *verter, trans*ion or wom?n. Patterns with wildcards use Unicode "
               "normalization and the active case setting, then match indexed terms as written. "
               "Plain clauses use the full preprocessing pipeline. Wildcards match one indexed "
               "term at a time, so use the vocabulary's stemmed or split form when applicable.")
    st.caption("Literal fragments supply k-grams for candidate lookup. Exact wildcard verification then checks each candidate. Patterns without usable grams can require scanning the vocabulary.")
    with st.form("tolerant_wildcard_form"):
        query = st.text_input("Wildcard query", value="comput*")
        mode = st.radio("Combine clauses", ["AND", "OR"], horizontal=True)
        if st.form_submit_button("Search wildcards"):
            data["wildcard"] = wildcard_search(index, query, options, mode)
    if result := data.get("wildcard"):
        st.write(f"Query: {result['original']} · {result['result_count']} matching documents")
        for row in result["expansions"]:
            count = len(row["matches"])
            st.write(f"{row['pattern']}: {len(row['candidates']):,} candidate terms → {count:,} verified matches")
            if count > 1000:
                st.warning("Large expansion. The full expansion is included in retrieval and CSV.")
        show_rows([dict(pattern=row["pattern"], term=term) for row in result["expansions"]
                   for term in row["matches"]], "Download wildcard expansions")
        show_documents(result, documents)

    st.subheader("Spelling Correction")
    with st.form("tolerant_spelling_form"):
        original = st.text_input("Potential misspelling", value="computr")
        distance = st.selectbox("Maximum edit distance", [1, 2])
        if st.form_submit_button("Find corrections"):
            terms = prepare_query(original, options)
            data["spelling"] = (original, terms, spelling(index, terms[0], distance)
                                if len(terms) == 1 else None)
            data.pop("corrected", None)
    if correction := data.get("spelling"):
        original, terms, result = correction
        if result is None:
            st.info("Enter a query that preprocesses into exactly one term.")
        else:
            st.write(f"Query: {original} · indexed form: {terms[0]} · "
                     f"{result['candidate_count']:,} candidates")
            rows = result["suggestions"]
            st.write(f"{len(rows):,} valid spelling suggestions within the executed edit-distance limit")
            show_rows(rows, "Download spelling suggestions")
            if rows:
                term = st.selectbox("Suggested correction", [row["term"] for row in rows])
                if st.button("Retrieve selected correction"):
                    data["corrected"] = (term, retrieve_documents(index.postings, [term]))
            else:
                st.info("No suggestions within the selected distance.")
    if corrected := data.get("corrected"):
        st.write(f"Documents for {corrected[0]}")
        show_documents(corrected[1], documents)

    st.subheader("Experiments")
    st.caption("Three timed repetitions per query. Exhaustive validation runs separately.")
    if st.button("Run Tolerant Retrieval Experiments"):
        with st.spinner("Benchmarking and validating against the full vocabulary…"):
            data["experiments"] = run_experiments(index, options)
    if experiments := data.get("experiments"):
        wildcards, corrections = experiments
        st.success("All expansions and spelling suggestions matched exhaustive validation.")
        st.caption("Spelling validation measures candidate completeness within the edit-distance limit. It does not measure whether the first suggestion is the intended word.")
        show_rows(wildcards, "Download wildcard experiments")
        show_rows(corrections, "Download spelling experiments")


def show_documents(result, documents):
    names = {doc["doc_id"]: doc["filename"] for doc in documents}
    if result["results"]:
        st.dataframe(pd.DataFrame([dict(row, Filename=names.get(row["Document ID"]))
                                   for row in result["results"]]), hide_index=True)
    else:
        st.info("No matching documents.")
