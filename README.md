# Information Retrieval Laboratory

This Information Retrieval assignment demonstrates end-to-end retrieval through one Streamlit application. The supplied engineering collection contains 65 original documents: 29 DOCX, 23 PDF, and 13 XLSX. Load it from the sidebar or upload multiple supported documents. Uploads replace the active collection and are processed in memory. The original collection is read only.

## Project checkout

- GitHub repository [information-retrieval-assignment-01-group-24](https://github.com/sravivarman/information-retrieval-assignment-01-group-24)
- Branch `main`

For a fresh setup, clone the repository to obtain the application, setup files, and all 65 original documents under `dataset/`. Run from the project root containing `app.py` and `dataset/`. Use the separately supplied private `pooled_evaluation.json` to restore the approved judgments.

## Install and run

The Streamlit entry point is `app.py`. Install the Python dependencies before downloading the NLTK resources. Use the same Python interpreter for setup, execution, and testing.

### Windows (PowerShell)

Run these commands from the folder where you want the checkout. If you already have a checkout, skip the clone and enter its directory.

```powershell
git clone https://github.com/sravivarman/information-retrieval-assignment-01-group-24.git
cd information-retrieval-assignment-01-group-24
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
python -m streamlit run app.py
```

Open [the local Streamlit app](http://localhost:8501) and keep PowerShell running. Press **Ctrl+C** when you finish. The application was validated on Windows with Python 3.14.7 and Python 3.12.10.

Long dataset filenames can hit Windows path-length limits. If that happens, clone directly under a short path such as `C:\IR`:

```powershell
Set-Location -LiteralPath 'C:\'
git clone https://github.com/sravivarman/information-retrieval-assignment-01-group-24.git IR
Set-Location -LiteralPath 'IR'
```

Then run the dependency, NLTK and Streamlit commands above from that directory.

### BITS Pilani Virtual Lab

The Virtual Lab workspace may reset after you close the session. Reuse an existing checkout in `/workspace/information-retrieval-assignment-01-group-24` when it is available. Skip the clone command in that case.

#### Terminal 1 — Installation and Streamlit

```bash
cd /workspace
git clone https://github.com/sravivarman/information-retrieval-assignment-01-group-24.git
cd information-retrieval-assignment-01-group-24

python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
python -m pip check

cd /workspace
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
chmod +x cloudflared
file cloudflared

cd /workspace/information-retrieval-assignment-01-group-24
python -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

The `cloudflared` executable is stored at `/workspace/cloudflared`, outside the project directory. The download is for **x86-64 Linux**. Check the architecture in the output from `file cloudflared` before running it.

#### Terminal 2 — Cloudflare Tunnel

Once Streamlit starts, use a second terminal. Confirm that the health endpoint returns `ok`.

```bash
cd /workspace
curl http://localhost:8501/_stcore/health
./cloudflared tunnel --url http://localhost:8501
```

Open the generated `trycloudflare.com` URL in a browser. Keep both terminals running while you use the app. The generated URL is temporary. Keep temporary tunnel URLs and private assessment data out of this README.

Before closing the Virtual Lab, download the experimental evidence and copy it to persistent storage. Open the saved files there to confirm that they are available for submission.

### Observed Virtual Lab results

These measurements were recorded during a previous Virtual Lab run. Versions and timings may differ in a new session.

| Check | Observed result |
|---|---|
| Python | 3.12.3 |
| Streamlit | 1.66.1 |
| Automated tests | 40/40 passed |
| Test execution time | 125.594 seconds |
| Documents extracted | 65 |
| Extraction errors | 0 |
| Extraction time | 40.52 seconds |
| Browser execution through Cloudflare Tunnel | Successful |

## Step-by-step demonstration

1. **Load and view documents.** In the sidebar, choose **Existing Dataset → Load Dataset**. Confirm 65 documents and zero extraction errors. Open **Document Inventory** to filter by format or category and **Document Viewer** to select a document and read its extracted text. To demonstrate upload, choose **Upload Documents**, select a PDF, DOCX, and XLSX, and click **Process Uploaded Documents**. Reload the original collection before using the approved assessment.
2. **Preprocess the corpus.** Open **Text Preprocessing**. Enable lowercasing and stop-word removal, choose **Split** for hyphen handling, and leave morphology at **None** to reproduce the E04 settings. Click **Preprocess Corpus**. Compare the before-and-after counts, then select a document in **Intermediate Preprocessing Stages** to inspect its transformations.
3. **Build the inverted index and search.** Open **Inverted Index & Retrieval** and click **Build Inverted Index**. Inspect the exact indexed term `converter` to see its postings and frequencies. Enter `power converter`, click **Search Documents** in **AND** mode, then repeat in **OR** mode and compare the returned documents.
4. **Compare stemming and lemmatization.** Follow [Restore the approved assessment](#restore-the-approved-assessment). In **Retrieval Evaluation**, inspect the **Stemming versus lemmatization** table. Compare E05 (Porter stemming) and E06 (WordNet lemmatization) against E04 (no morphology), using pool-relative MAP@10 and vocabulary size.
5. **Compare phrase indexes.** Open **Phrase Retrieval**, click **Build Phrase Indexes**, and use the **Try "artificial neural networks"** shortcut. Compare biword postings, positional offsets, and direct-scan results. Inspect the extra biword result to see where its adjacent pairs occur separately. Repeat with `renewable energy generation` and `power electronic converters`. Use **Run All Phrase Experiments** for the comparative table.
6. **Compare dictionary search structures.** Open **Dictionary Search**, leave the B-tree at minimum degree 8, and click **Build BST and B-Tree**. Enter `power converter` and click **Search both dictionaries**. Use **Run All Dictionary Experiments** to capture the multi-query comparison. Record tree lookup and end-to-end query times separately.
7. **Demonstrate tolerant retrieval.** Open **Tolerant Retrieval**, leave the gram length at 3, and click **Build K-gram Index**. Enter `comput*` and click **Search wildcards**. Then enter `converer`, click **Find corrections**, select `converter`, and click **Retrieve selected correction**. Use **Run Tolerant Retrieval Experiments** for the wildcard and spelling comparison tables.
8. **Collect evidence.** Capture the frontend results and experimental tables for your report. When using an export button, confirm the file appears in your browser's download location and opens correctly. Keep the approved assessment JSON private.

## Eight-tab workflow

| Tab | Demonstration | Source |
|---|---|---|
| Document Inventory | Load or upload a collection, inspect extraction errors and filter by category or format | `app.py`, `document_loader.py` |
| Document Viewer | Select a document by ID and view its extracted text | `app.py`, `document_loader.py` |
| Text Preprocessing | Compare token and vocabulary counts, inspect stages, and select case, stop words, hyphens, Porter stemming or WordNet lemmatization | `app.py`, `preprocessing.py` |
| Inverted Index & Retrieval | Build postings, inspect TF, DF and CF, and run AND/OR searches | `app.py`, `inverted_index.py` |
| Retrieval Evaluation | Generate or restore pooled judgments, compare E01–E08 and inspect E04, E05 and E06 side by side | `evaluation_ui.py`, `evaluation.py` |
| Phrase Retrieval | Inspect biword and positional postings, compare exact offsets with direct scanning and inspect false positives | `phrase_ui.py`, `phrase_retrieval.py` |
| Dictionary Search | Compare genuine BST and B-tree dictionaries, inspect rankings and measure lookup and retrieval separately | `dictionary_ui.py`, `dictionary_search.py` |
| Tolerant Retrieval | Explore k-grams, wildcard expansion, and explicit selection of an edit-distance correction | `kgram_ui.py`, `kgram_index.py` |

Numeric tokens are retained in interactive preprocessing. E08 retains numeric removal as a frozen experimental configuration. The inverted index and its queries use the last applied configuration. Rankings use matched distinct term count, total term frequency, then ascending document ID.

## Restore the approved assessment

The approved `pooled_evaluation.json` is supplied privately and is excluded from the public repository. The deterministic loader orders relative path components case-insensitively with an exact-path tie-break to preserve the approved document IDs across Windows and Linux.

1. Load the original dataset and open **Retrieval Evaluation**.
2. Open **Start or restore an experiment**. Select the private file in **Pooled assessment JSON** or place it beside `app.py`. Click **Restore pooled assessment**.
3. Confirm 119/119 judgments, 63 relevant, 56 not relevant and zero unjudged. The frozen protocol uses ten queries, E01–E08, AND retrieval, pool depth 10 and evaluation cutoff 10.
4. Enable **Show pooled effectiveness evaluation**. Inspect performance, query-level and aggregate metrics, provenance, and the E04/E05/E06 morphology comparison. JSON and CSV downloads are generated in memory.

A new protocol requires compatible judgments. Keep an export before replacing the session or local save. Precision uses fixed cutoffs. Recall, F1 and AP/MAP are relative to the judged pool. Recall, F1 and AP are undefined for zero-relevant pools. The approved set includes eight independently human-assessed and 111 AI-assisted, user-approved judgments.

## Reproduce the fresh Virtual Lab benchmark

Run from the public distribution Git checkout because the runner records `git rev-parse HEAD`. After installing dependencies and NLTK resources in the Virtual Lab, record the current commit and run the evaluation.

```bash
git rev-parse HEAD
python virtual_lab_evaluation.py --assessment /workspace/private/pooled_evaluation.json --output-dir /workspace/private/fresh_evaluation
```

Place the approved assessment at the private path before running. The output parent must exist and the output directory must be new. Keep both the assessment and the generated validated assessment private. The runner checks the checksum, collection signature, 80 rankings, pool provenance and all 119 judgments. To inspect fresh measurements in Streamlit, upload the generated `validated_lab_assessment.json` using the same restore controls.

## Prepare the assignment submission

1. Include the Streamlit source, supporting files, original dataset, and this README.
2. Include the report with experimental tables, your interpretation of the results, and screenshots or a short recording of the running application.
3. Save the result exports and demo evidence in persistent storage and open them there to verify they are usable. Keep a separate private backup of the approved assessment JSON. On a fresh checkout, follow [Restore the approved assessment](#restore-the-approved-assessment) and confirm **119/119** judgments.

## Experiments and interpretation

- For phrase retrieval, try **artificial neural networks**, **renewable energy generation**, and **power electronic converters**. Adjacent biword pairs can occur separately in one document. Consecutive positions and direct scanning verify a contiguous normalized sequence. Punctuation and extraction boundaries within a document are discarded. **Run All Phrase Experiments** covers ten workloads, including bounded automatic discovery. It measures 30 retrieval repetitions after a warm-up and five construction runs. These metrics measure normalized phrase accuracy.
- Dictionary search defaults to B-tree minimum degree 8. Advanced controls expose degrees 2, 4, 8, 16 and 32. **Run All Dictionary Experiments** compares 15 queries across the BST and each degree, producing 90 rows. Compare lookup, postings/ranking and total search using the same queries. Results depend on the workload, seeded insertion order and runtime.
- Tolerant retrieval starts at `k=3`. Try `comput*` or `wom?n`. Wildcard clauses use the indexed form, then exact verification, while plain clauses use the complete preprocessing pipeline. Try `converer`, select a correction, and retrieve it explicitly. The experiment covers ten wildcard and ten spelling workloads with three timed repetitions and a separate exhaustive completeness check. Candidate completeness does not measure user intent.
- For the assignment report, interpret preprocessing and morphology quality, phrase accuracy, tree timings, tolerant retrieval, limitations, and improvements. Local timings depend on caches and runtime overhead.
