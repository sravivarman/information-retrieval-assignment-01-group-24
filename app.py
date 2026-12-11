import streamlit as st
import pandas as pd
from evaluation_ui import render_pooled_evaluation
from phrase_ui import render_phrase_retrieval, reset_phrase_state
from dictionary_ui import render_dictionary_search, reset_dictionary_state

from kgram_ui import render_tolerant_retrieval

from pathlib import Path
from time import perf_counter

from document_loader import (
    load_dataset,
    extract_text
)

from preprocessing import (
    preprocess_corpus,
    preprocessing_trace
)

from inverted_index import (
    build_inverted_index,
    get_dictionary,
    inspect_term,
    search
)

st.set_page_config(
    page_title="Information Retrieval System",
    page_icon="🔍",
    layout="wide"
)


st.title("Information Retrieval Laboratory")

st.caption(
    "Information Retrieval | Assignment 01 | "
    "BITS Pilani WILP"
)


if "documents" not in st.session_state:
    st.session_state.documents = []

if "errors" not in st.session_state:
    st.session_state.errors = []

if "extraction_time" not in st.session_state:
    st.session_state.extraction_time = 0.0

if (st.session_state.get("preprocessing_result") or {}).get("options", {}).get("numeric_removal"):
    st.session_state.preprocessing_result = None
    st.session_state.inverted_index_result = None
    st.session_state.retrieval_result = None

if "preprocessing_result" not in st.session_state:
    st.session_state.preprocessing_result = None

if "inverted_index_result" not in st.session_state:
    st.session_state.inverted_index_result = None

if "retrieval_result" not in st.session_state:
    st.session_state.retrieval_result = None

# ----------------------------------------
# Dataset input
# ----------------------------------------

st.sidebar.header("Dataset Configuration")

source = st.sidebar.radio(
    "Document source",
    [
        "Existing Dataset",
        "Upload Documents"
    ]
)


if source == "Existing Dataset":

    st.sidebar.info(
        "Load documents from the dataset folder."
    )

    if st.sidebar.button("Load Dataset"):

        with st.spinner("Extracting documents..."):

            start = perf_counter()

            documents, errors = load_dataset()

            reset_phrase_state()
            reset_dictionary_state()
            st.session_state.pop("pool_data", None)
            st.session_state.pop("pool_signature", None)
            st.session_state.pop("tolerant_data", None)
            st.session_state.documents = documents
            st.session_state.errors = errors
            st.session_state.preprocessing_result = None
            st.session_state.inverted_index_result = None
            st.session_state.retrieval_result = None


            st.session_state.extraction_time = (
                perf_counter() - start
            )


else:

    uploaded_files = st.sidebar.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "xlsx"],
        accept_multiple_files=True
    )

    if st.sidebar.button("Process Uploaded Documents"):

        documents = []
        errors = []

        start = perf_counter()

        with st.spinner("Processing uploaded documents..."):

            for file in uploaded_files or []:

                try:

                    text = extract_text(
                        file.name,
                        file.getvalue()
                    )

                    if not text:
                        raise ValueError(
                            "No extractable text"
                        )

                    documents.append({
                        "doc_id": len(documents) + 1,
                        "filename": file.name,
                        "path": file.name,
                        "category": "Uploaded Documents",
                        "format": Path(
                            file.name
                        ).suffix.lower(),
                        "size_bytes": file.size,
                        "text": text,
                        "characters": len(text),
                        "words": len(text.split())
                    })

                except Exception as error:

                    errors.append({
                        "filename": file.name,
                        "error": str(error)
                    })

        reset_phrase_state()
        reset_dictionary_state()
        st.session_state.pop("pool_data", None)
        st.session_state.pop("pool_signature", None)
        st.session_state.pop("tolerant_data", None)
        st.session_state.documents = documents
        st.session_state.errors = errors
        st.session_state.preprocessing_result = None
        st.session_state.inverted_index_result = None
        st.session_state.retrieval_result = None

        st.session_state.extraction_time = (
            perf_counter() - start
        )


if st.sidebar.button("Clear Dataset"):

    reset_phrase_state()
    reset_dictionary_state()
    st.session_state.pop("pool_data", None)
    st.session_state.pop("pool_signature", None)
    st.session_state.pop("tolerant_data", None)
    st.session_state.documents = []
    st.session_state.errors = []
    st.session_state.extraction_time = 0.0
    st.session_state.preprocessing_result = None
    st.session_state.inverted_index_result = None
    st.session_state.retrieval_result = None


documents = st.session_state.documents
errors = st.session_state.errors



# ----------------------------------------
# Dataset summary
# ----------------------------------------

st.header("Dataset Overview")
if documents:
    is_upload = all(d["category"] == "Uploaded Documents" for d in documents)
    st.caption("Active collection: uploaded documents." if is_upload else
               "Active collection: supplied repository dataset.")
st.caption("Supported formats: PDF, DOCX and XLSX.")

c1, c3, c4 = st.columns(3)

c1.metric(
    "Documents extracted",
    len(documents)
)

c3.metric(
    "Extraction Errors",
    len(errors)
)

c4.metric(
    "Extraction Time",
    f"{st.session_state.extraction_time:.2f} s"
)


if errors:

    with st.expander("Extraction Errors"):

        st.dataframe(
            pd.DataFrame(errors),
            hide_index=True
        )


if not documents:

    st.info(
        "Load the existing dataset or upload documents "
        "using the sidebar."
    )

    st.stop()


if len(documents) >= 50:

    st.success(
        "Minimum 50-document requirement satisfied."
    )

else:

    st.warning(
        "Fewer than 50 documents are currently loaded."
    )


# ----------------------------------------
# Document inventory
# ----------------------------------------

overview_tab, viewer_tab, preprocessing_tab, index_tab, evaluation_tab, phrase_tab, dictionary_tab, tolerant_tab = st.tabs([
    "Document Inventory",
    "Document Viewer",
    "Text Preprocessing",
    "Inverted Index & Retrieval",
    "Retrieval Evaluation",
    "Phrase Retrieval",
    "Dictionary Search",
    "Tolerant Retrieval"
])


with overview_tab:

    inventory = pd.DataFrame([
        {
            "Document ID": d["doc_id"],
            "Filename": d["filename"],
            "Category": d["category"],
            "Format": d["format"],
            "Size (MB)": round(
                d["size_bytes"] / 1024**2, 3
            ),
            "Characters": d["characters"],
            "Extracted words": d["words"],
            "Extraction status": "Extracted"
        }
        for d in documents
    ])

    left, right = st.columns(2)

    with left:

        categories = st.multiselect(
            "Filter by category",
            sorted(inventory["Category"].unique())
        )

    with right:

        formats = st.multiselect(
            "Filter by format",
            sorted(inventory["Format"].unique())
        )

    filtered = inventory.copy()

    if categories:

        filtered = filtered[
            filtered["Category"].isin(categories)
        ]

    if formats:

        filtered = filtered[
            filtered["Format"].isin(formats)
        ]

    st.dataframe(
        filtered,
        hide_index=True,
        width="stretch"
    )

# ----------------------------------------
# Document viewer
# ----------------------------------------

with viewer_tab:

    document_map = {
        d["doc_id"]: d for d in documents
    }

    selected_id = st.selectbox(
        "Select a document",
        options=list(document_map),
        format_func=lambda doc_id: (
            f'{doc_id:02d} - '
            f'{document_map[doc_id]["filename"]}'
        )
    )

    selected = document_map[selected_id]

    st.subheader(selected["filename"])
    st.caption(
        f"Document ID {selected_id:02d} · {selected['format'].upper()} · "
        f"{selected['category']} · Extraction successful"
    )

    st.text_area(
        "Extracted Document Text",
        value=selected["text"],
        height=400,
        disabled=True
    )


# ----------------------------------------
# Text preprocessing
# ----------------------------------------

with preprocessing_tab:

    st.header("Text Preprocessing")

    st.markdown(
        "Configure preprocessing operations and "
        "observe their impact on the document collection."
    )

    st.subheader("Preprocessing Configuration")

    with st.form("preprocessing_configuration"):

        left, right = st.columns(2)

        with left:

            lowercase = st.checkbox(
                "Lowercase normalization",
                value=True
            )

            stopword_removal = st.checkbox(
                "Remove stop words",
                value=True
            )

        with right:

            hyphen_mode = st.selectbox(
                "Hyphen handling",
                ["preserve", "split", "merge"],
                format_func=str.capitalize
            )

            morphology = st.selectbox(
                "Morphological normalization",
                ["none", "stemming", "lemmatization"],
                format_func=str.capitalize
            )

        st.caption(
            "Unicode normalization and tokenization "
            "are always applied."
        )

        run_preprocessing = st.form_submit_button(
            "Preprocess Corpus",
            type="primary"
        )

    options = {
        "lowercase": lowercase,
        "stopword_removal": stopword_removal,
        "hyphen_mode": hyphen_mode,
        "numeric_removal": False,
        "morphology": morphology
    }

    if run_preprocessing:

        st.session_state.preprocessing_result = None
        st.session_state.inverted_index_result = None
        reset_dictionary_state()
        st.session_state.retrieval_result = None

        try:

            with st.spinner("Preprocessing documents..."):

                result = preprocess_corpus(
                    documents,
                    **options
                )

                st.session_state.preprocessing_result = result

        except LookupError:

            st.error(
                "Required NLTK resources are missing. "
                "Install stopwords and wordnet."
            )

        except Exception as error:

            st.error(f"Preprocessing failed: {error}")

    result = st.session_state.preprocessing_result

    if result is None:

        st.info(
            "Configure the preprocessing options "
            "and click Preprocess Corpus."
        )

    else:

        st.success(
            f'Preprocessing completed for '
            f'{len(result["documents"])} documents.'
        )

        # ----------------------------------------
        # Applied configuration
        # ----------------------------------------

        with st.expander("Applied Configuration"):

            applied = result["options"]

            configuration = pd.DataFrame([
                {
                    "Operation": "Unicode normalization",
                    "Setting": "Enabled"
                },
                {
                    "Operation": "Tokenization",
                    "Setting": "Enabled"
                },
                {
                    "Operation": "Lowercase normalization",
                    "Setting": (
                        "Enabled"
                        if applied["lowercase"]
                        else "Disabled"
                    )
                },
                {
                    "Operation": "Stop-word removal",
                    "Setting": (
                        "Enabled"
                        if applied["stopword_removal"]
                        else "Disabled"
                    )
                },
                {
                    "Operation": "Hyphen handling",
                    "Setting": applied["hyphen_mode"]
                },
                {
                    "Operation": "Numerical token removal",
                    "Setting": (
                        "Enabled"
                        if applied["numeric_removal"]
                        else "Disabled"
                    )
                },
                {
                    "Operation": "Morphological normalization",
                    "Setting": applied["morphology"]
                }
            ])

            st.dataframe(
                configuration,
                hide_index=True,
                width="stretch"
            )

        # ----------------------------------------
        # Corpus statistics
        # ----------------------------------------

        st.subheader("Before and After Comparison")

        st.dataframe([
            {"Measure": label, "Before": result[f"original_{key}"],
             "After": result[f"processed_{key}"], "Reduction (%)": round(result[f"{reduction}_reduction"], 2)}
            for label, key, reduction in (
                ("Total tokens", "tokens", "token"),
                ("Vocabulary size", "vocabulary", "vocabulary"),
            )
        ], hide_index=True, width="stretch")
        st.caption(f"Processing time: {result['processing_time']:.3f} s. Numeric tokens are retained.")

        st.subheader("Most Frequent Terms")

        top_n = st.slider(
            "Number of frequent terms",
            min_value=5,
            max_value=30,
            value=15,
            step=5
        )

        original_frequency = pd.DataFrame(
            result["original_frequencies"].most_common(top_n),
            columns=["Term", "Frequency"]
        )

        processed_frequency = pd.DataFrame(
            result["processed_frequencies"].most_common(top_n),
            columns=["Term", "Frequency"]
        )

        left, right = st.columns(2)

        with left:

            st.markdown("**Before Preprocessing**")

            st.dataframe(
                original_frequency,
                hide_index=True,
                width="stretch"
            )

        with right:

            st.markdown("**After Preprocessing**")

            st.dataframe(
                processed_frequency,
                hide_index=True,
                width="stretch"
            )

        # ----------------------------------------
        # Document-wise statistics
        # ----------------------------------------

        with st.expander("Document-wise Preprocessing Statistics"):
            st.dataframe(pd.DataFrame(result["document_statistics"]), hide_index=True, width="stretch")

        # ----------------------------------------
        # Intermediate preprocessing stages
        # ----------------------------------------

        st.subheader(
            "Intermediate Preprocessing Stages"
        )

        st.caption(
            "Inspect how individual preprocessing operations "
            "transform a selected document."
        )

        trace_document_map = {
            document["doc_id"]: document
            for document in documents
        }

        trace_id = st.selectbox(
            "Select document for preprocessing inspection",
            options=list(trace_document_map),
            format_func=lambda doc_id: (
                f'{doc_id:02d} - '
                f'{trace_document_map[doc_id]["filename"]}'
            )
        )

        trace_document = trace_document_map[trace_id]

        sample_length = st.select_slider(
            "Characters to inspect",
            options=[250, 500, 1000, 2000, 5000],
            value=500
        )

        sample_text = trace_document["text"][:sample_length]

        st.markdown("**Original Text Sample**")

        st.text_area(
            "Original text",
            value=sample_text,
            height=180,
            disabled=True,
            label_visibility="collapsed"
        )

        stages = preprocessing_trace(
            sample_text,
            **result["options"]
        )

        stage_statistics = pd.DataFrame([
            {
                "Stage": stage,
                "Tokens": len(tokens),
                "Vocabulary": len(set(tokens))
            }
            for stage, tokens in stages.items()
        ])

        st.dataframe(
            stage_statistics,
            hide_index=True,
            width="stretch"
        )

        st.caption("Stages follow execution order. The table counts tokens in this sample.")
        st.write("Final processed tokens · first 40", list(stages.values())[-1][:40])
        for stage, tokens in stages.items():

            with st.expander(stage):

                st.write(
                    f"Tokens: {len(tokens):,} | "
                    f"Vocabulary: {len(set(tokens)):,}"
                )

                st.code(
                    " | ".join(tokens),
                    language=None,
                    wrap_lines=True
                )

        # ----------------------------------------
        # Observations
        # ----------------------------------------

        st.info(
            "Vocabulary reduction alone does not establish "
            "better retrieval effectiveness. Retrieval quality "
            "will be evaluated using relevance-based experiments."
        )

# ----------------------------------------
# Inverted index and query retrieval
# ----------------------------------------

with index_tab:
    st.header("Inverted Index and Query Retrieval")
    processed = st.session_state.preprocessing_result

    if processed is None:
        st.info("Run Text Preprocessing before building the inverted index.")
    else:
        st.caption("The index and queries use the last applied preprocessing configuration.")
        with st.expander("Applied preprocessing configuration"):
            st.dataframe(pd.DataFrame([
                {"Operation": key.replace("_", " ").capitalize(), "Setting": str(value)}
                for key, value in processed["options"].items()
            ]), hide_index=True, width="stretch")

        if st.button("Build Inverted Index", type="primary"):
            st.session_state.inverted_index_result = None
            st.session_state.retrieval_result = None
            try:
                with st.spinner("Constructing inverted index..."):
                    st.session_state.inverted_index_result = build_inverted_index(processed["documents"])
            except Exception as error:
                st.error(f"Index construction failed: {error}")

        index_result = st.session_state.inverted_index_result
        if index_result is None:
            st.info("Click Build Inverted Index to construct the term dictionary and postings.")
        else:
            index = index_result["index"]
            st.subheader("Index Statistics")
            c1, c2, c3 = st.columns(3)
            c1.metric("Indexed Documents", index_result["document_count"])
            c2.metric("Dictionary Size", f'{index_result["vocabulary_size"]:,}')
            c3.metric("Total Tokens", f'{index_result["total_tokens"]:,}')
            c1, c2 = st.columns(2)
            c1.metric("Total Postings", f'{index_result["total_postings"]:,}')
            c2.metric("Construction Time", f'{index_result["construction_time"]:.6f} s')
            consistent = (
                index_result["document_count"] == len(processed["documents"])
                and index_result["vocabulary_size"] == processed["processed_vocabulary"]
                and index_result["total_tokens"] == processed["processed_tokens"]
                and sum(sum(p.values()) for p in index.values()) == processed["processed_tokens"]
            )
            if consistent:
                st.success("Index consistency checks passed: document count, vocabulary and token frequencies match preprocessing.")
            else:
                st.error("Index consistency check failed.")

            index_document_map = {d["doc_id"]: d for d in documents}
            st.subheader("Dictionary and Postings Inspection")
            st.caption("Term frequency counts occurrences in a document. Document frequency counts containing documents. Collection frequency counts occurrences across the collection.")
            dictionary = get_dictionary(index)
            prefix = st.text_input("Filter dictionary by prefix (indexed form)", key="dictionary_prefix")
            filtered_terms = [term for term in dictionary if term.startswith(prefix)]
            limit = st.selectbox("Dictionary rows to display", [25, 50, 100, 250], key="dictionary_limit")
            st.caption(f"Showing {min(limit, len(filtered_terms)):,} of {len(filtered_terms):,} matching terms.")
            dictionary_rows = []
            for term in filtered_terms[:limit]:
                detail = inspect_term(index, term)
                dictionary_rows.append({
                    "Term": term,
                    "Document Frequency": detail["document_frequency"],
                    "Collection Frequency": detail["collection_frequency"],
                    "Postings List": ", ".join(str(p["Document ID"]) for p in detail["postings"])
                })
            st.dataframe(pd.DataFrame(dictionary_rows, columns=["Term", "Document Frequency", "Collection Frequency", "Postings List"]), hide_index=True, width="stretch")

            lookup_term = st.text_input("Inspect a term (exact indexed form)", value="power", key="index_lookup_term")
            if lookup_term:
                detail = inspect_term(index, lookup_term)
                c1, c2 = st.columns(2)
                c1.metric("Document Frequency", detail["document_frequency"])
                c2.metric("Collection Frequency", detail["collection_frequency"])
                if detail["postings"]:
                    rows = [dict(p, Filename=index_document_map[p["Document ID"]]["filename"]) for p in detail["postings"]]
                    st.dataframe(pd.DataFrame(rows)[["Document ID", "Filename", "Term Frequency"]], hide_index=True, width="stretch")
                else:
                    st.info("This term is not in the dictionary.")

            st.subheader("Query Retrieval")
            with st.form("index_query_form"):
                query = st.text_input("Enter search query", value="power electronic converters")
                mode = st.radio("Retrieval mode", ["AND", "OR"], horizontal=True)
                st.caption("AND requires all processed query terms; OR requires at least one. Single-term queries work in either mode.")
                run_search = st.form_submit_button("Search Documents", type="primary")
            if run_search:
                st.session_state.retrieval_result = None
                try:
                    st.session_state.retrieval_result = search(index, query, processed["options"], mode)
                except Exception as error:
                    st.error(f"Search failed: {error}")

            retrieval = st.session_state.retrieval_result
            if retrieval is not None:
                st.write("Executed query:", retrieval["original_query"])
                st.write("Retrieval mode:", retrieval["mode"])
                st.write("Processed query terms (unique):", ", ".join(retrieval["query_tokens"]) or "None")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Retrieved Documents", retrieval["result_count"])
                c2.metric("Query Preprocessing", f'{retrieval["preprocessing_time"] * 1000:.4f} ms')
                c3.metric("Retrieval Time", f'{retrieval["retrieval_time"] * 1000:.4f} ms')
                c4.metric("Total Search Time", f'{retrieval["total_search_time"] * 1000:.4f} ms')
                st.subheader("Query Term Postings")
                if retrieval["term_postings"]:
                    st.dataframe(pd.DataFrame([
                        dict(p, **{"Postings List": ", ".join(map(str, p["Postings List"]))})
                        for p in retrieval["term_postings"]
                    ]), hide_index=True, width="stretch")
                if not retrieval["query_tokens"]:
                    st.warning("No searchable terms remain after preprocessing.")
                elif not retrieval["results"]:
                    st.info("No matching documents found.")
                else:
                    st.subheader("Retrieved Documents")
                    rows = []
                    for rank, match in enumerate(retrieval["results"], 1):
                        doc = index_document_map[match["Document ID"]]
                        rows.append({"Rank": rank, "Document ID": doc["doc_id"], "Filename": doc["filename"], "Category": doc["category"], "Matched Terms": ", ".join(match["Matched Terms"]), "Matched Term Count": match["Matched Term Count"], "Total Term Frequency": match["Total Term Frequency"]})
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                    selected_match = st.selectbox("View a retrieved document", retrieval["document_ids"], format_func=lambda doc_id: f'{doc_id:02d} - {index_document_map[doc_id]["filename"]}', key="retrieved_document")
                    st.text_area("Retrieved document text", index_document_map[selected_match]["text"], height=300, disabled=True)
                st.caption("Rankings sort by descending matched distinct terms, descending summed term frequency, then ascending document ID. Retrieval time includes postings inspection and ranking.")


with evaluation_tab:
    render_pooled_evaluation(documents, use_bundled=not is_upload and not errors)


with phrase_tab:
    render_phrase_retrieval(documents)

with dictionary_tab:
    render_dictionary_search(documents)

with tolerant_tab:
    render_tolerant_retrieval(documents)
