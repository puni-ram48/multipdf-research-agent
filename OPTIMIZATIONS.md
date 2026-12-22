# 🛠️ System Optimizations & Engineering Trade-Offs

This document details the step-by-step engineering challenges, debugging processes, and performance optimizations implemented while building the **MultiPDF Research Agent**.

---

## 📌 Milestone Summary

1. **LLM Provider Transition & Rate-Limit Resilience**
2. **Structure-Aware Parsing & False-Positive Table Reduction**
3. **Ingestion Latency Reduction (4–5 mins ➔ 1–2 mins)**
4. **Incremental Multi-PDF Indexing (Session Persistence)**
5. **Page-Accurate, Layout-Aware Chunking**
6. **Startup Stalls When Postgres Is Down**
7. **Retrieval Evaluation on QASPER**
8. **Out-of-Memory Crashes During Embedding**
9. **Hybrid Search (BM25 + Dense with Reciprocal Rank Fusion)**
10. **Answer Evaluation (LLM-as-Judge on QASPER)**
11. **How Much to Trust These Numbers (Sample Size and Constraints)**
12. **Several Users at Once, and Logs to Debug Them**

---

## 1. LLM Provider Transition & Rate-Limit Resilience

### 🚨 Problem
Initial prototypes relied on Google's Gemini API free tier. During multi-turn conversational testing and chunk extraction evaluations, requests frequently hit strict rate limits (`HTTP 429: Resource Exhausted`), causing UI freezes and failing tests.

### 💡 Root Cause
Free-tier API quotas and burst-rate limits could not support continuous retrieval evaluation and concurrent prompt construction during rapid user queries.

### 🛠️ Fix & Optimization
* **Provider Switch**: Migrated the inference pipeline to **Groq Cloud (LPUs)** utilizing `openai/gpt-oss-120b` / `llama-3.3-70b-versatile` for hardware-accelerated token generation.
* **Resilience Layer**: Wrapped API calls inside exponential backoff retry logic using the `tenacity` library to gracefully retry transient `503` or `429` status codes:
  ```python
  @retry(
      stop=stop_after_attempt(3),
      wait=wait_exponential(multiplier=1, min=2, max=10),
      retry=retry_if_exception_type(Exception)
  )
  def _call_llm_with_retry(self, messages):
      return self.llm.invoke(messages)


---

## 2. Structure-Aware Parsing & False-Positive Table Reduction

### 🚨 Problem

When parsing multi-column academic papers (e.g., IEEE/ACM 2-column layouts), the UI sidebar reported inflated table counts (e.g., detecting **35 tables** on a paper containing only **5 real tables**).

### 💡 Root Cause

1. **Layout Grid Misclassification**: Standard layout extractors misclassified aligned author metadata, copyright notice boxes, and indented bullet points as individual micro-tables.
2. **Naive Metric Counting**: Table counts were measured using raw Markdown pipe divider strings (`docling_md.count("|---")`), counting sub-header splits and multi-page table chunks multiple times.

### 🛠️ Fix & Optimization

Implemented a heuristic filtering function (`count_real_tables`) inside `PDFParserService` that validates Markdown table structures before incrementing metrics:

* **Row/Column Heuristic**: Requires a minimum of 3 contiguous pipe-delimited lines (`| Header |`, `|---|`, `| Data |`).
* **Metadata Filtering**: Automatically ignores non-table grids containing metadata phrases (`ACM acknowledges`, `Copyright`, `arXiv:`, `Department of`).

---

## 3. Ingestion Pipeline Latency Reduction

### 🚨 Problem

Uploading a 13-page academic PDF initially took **4 to 5 minutes** to process before becoming queryable.

### 💡 Root Cause

1. **Model Cold-Start**: Docling layout models and HuggingFace embedding weights were being loaded from disk on demand during the first upload request.
2. **Unnecessary OCR Overhead**: Docling defaulted to running full-page Optical Character Recognition (OCR) on every page, taking 10–20 seconds per page on CPU hardware.

### 🛠️ Fix & Optimization

* **Lifespan Model Pre-Warming**: Pre-loaded `BAAI/bge-large-en-v1.5` embeddings and Docling converter models into RAM during FastAPI's startup event (`lifespan`), eliminating cold-start delays.
* **Adaptive Hybrid Parser**: Built an inspection function (`is_scanned_or_handwritten`) that checks for digital text layers in `<5ms`. Standard digital papers bypass OCR (`do_ocr = False`) with multi-threaded CPU acceleration (`OMP_NUM_THREADS = 8`), while handwritten/scanned files automatically route to OCR.

### 📊 Benchmark Results

| Document Type | Pages | Processing Time (Before) | Processing Time (After) | Improvement |
| --- | --- | --- | --- | --- |
| Short Paper | 3 – 4 pages | ~2 minutes | **~45 – 60 seconds** | **~2× Faster** |
| Long Benchmark Paper | 13 pages | ~4.5 minutes | **~1.5 – 2 minutes** | **~2.5× Faster** |

---

## 4. Incremental Multi-PDF Indexing

### 🚨 Problem

When users uploaded paper #1 and later uploaded paper #2 to the same chat session, the system wiped the existing vector store and re-indexed both papers from scratch, wasting processing time.

### 💡 Root Cause

The `build_index` function cleared the session index directory (`faiss_{session_id}`) on every `POST /api/v1/ingest` request.

### 🛠️ Fix & Optimization

Updated `VectorStoreService.build_index` to inspect if a session index already exists. If found, it appends only the new document chunks using `FAISS.add_documents()`:

```python
if os.path.exists(os.path.join(index_path, "index.faiss")):
    existing_vector_store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    existing_vector_store.add_documents(chunks)
    existing_vector_store.save_local(index_path)

```

* **Result**: Uploading additional PDFs to an active session indexes only the newly added file, reducing incremental upload times to seconds.

---

## 5. Page-Accurate, Layout-Aware Chunking

### 🚨 Problem

Almost every citation said **p.1**, whatever page the answer came from. Large tables were also effectively unsearchable, and multi-paper questions mixed up which paper said what.

### 💡 Root Cause

1. **Page numbers were thrown away**: Docling's output was flattened with `export_to_markdown()` into one string per PDF. The chunks had no `page` metadata, so the citation code fell back to its default of `1`.
2. **Tables were padded and oversized**: Docling pads every Markdown column to its widest cell. Table 3 of *Attention Is All You Need* became one ~10,000-character chunk, and `bge-large` only embeds the first 512 tokens, so most rows could never be retrieved.
3. **Chunks had no source labels in the prompt**: retrieved chunks were joined as plain text, so the LLM could not tell which paper a passage came from.
4. **Subsections lost their section**: "6.2 Model Variations" was classified as *Methodology* (it contains "model") even though it sits under *6 Results*.

### 🛠️ Fix & Optimization

* **Layout blocks**: Docling's document tree is walked item by item. Each paragraph, heading, table and caption becomes a block with its page(s) and bounding box (converted to top-left PDF coordinates). The PyMuPDF fallback produces the same blocks from `get_text("blocks")`.
* **Section-aware chunking**: blocks are grouped up to `CHUNK_SIZE` without crossing section boundaries, with whole-paragraph overlap. Each chunk records `spans`: which character range came from which page and box (the basis for in-PDF highlighting).
* **Tables**: cell padding is trimmed, and tables over `CHUNK_SIZE` are split by rows with the caption and header repeated in each piece.
* **Section hierarchy**: numbered subsections inherit their parent's group (3.x → Methodology, 6.x → Results).
* **Labelled context**: each chunk is shown to the LLM as `[S1] (paper: x.pdf, pp.8-9, section: 6.1 Machine Translation)`, and the API returns citations in the same order.

### 📊 Result (Attention Is All You Need, 15 pages)

| Metric | Before | After |
| --- | --- | --- |
| Distinct pages appearing in citations | 1 (all "p.1") | all 15 |
| Largest chunk (Table 3) | ~9,955 chars | ~2,000 chars |
| "Which Table 3 variant has the best dev BLEU, and how many parameters?" | table rows mostly outside the embedded window | answered correctly (big model, 26.4 BLEU, 213M params), cited p.9 |

---

## 6. Startup Stalls When Postgres Is Down

### 🚨 Problem

With Postgres not running locally, the backend took **4 min 20 s** to start, and each chat turn would have blocked for the same time while saving.

### 💡 Root Cause

libpq has no connection timeout by default and tries `localhost` on both `::1` and `127.0.0.1`. Persistence is best-effort, but the attempt still blocked the request.

### 🛠️ Fix

`connect_args={"connect_timeout": 3}` on the SQLAlchemy engine. Startup with the database down now takes ~6 s. Chat turns fail the save quickly, log a warning, and still answer.

### Related finding: model pre-warming was a no-op for Docling

`main.py` "pre-warmed" Docling by reading `pdf_parser_service.digital_converter`, but `DocumentConverter` only loads its models on the first `convert()`. Startup now calls `initialize_pipeline(InputFormat.PDF)`. Parsing the same 15-page paper took **38 s** on the first upload after startup, compared with **89 s** on a cold converter.

---

## 7. Retrieval Evaluation on QASPER

### 🚨 Problem

No change to the RAG pipeline could be shown to help or hurt, because nothing measured quality. The keyword-overlap "grounding" score gave a correct answer 53%, so it was not a usable metric.

### 🛠️ What was built

`eval/qasper_retrieval.py` takes a fixed random sample of 30 papers (107 answerable questions) from the QASPER test split. It downloads each PDF from arXiv and runs it through the app's real parser, chunker, embedding model and `retrieve()`. It then checks whether the retrieved chunks contain the evidence paragraphs that QASPER's human annotators marked. See `eval/README.md` for the metrics.

### 🤔 Choices and the alternatives not taken

| Decision | Chosen | Not chosen, and why |
| --- | --- | --- |
| Question set | **QASPER** (5,049 human-written questions on 1,585 NLP papers, evidence marked by annotators, includes unanswerable questions, CC-BY-4.0) | **Handwritten questions**: slow to write and less credible than a published benchmark. **PeerQA**: higher quality but only 579 questions and a non-commercial license; a good second benchmark later. **SPIQA**: questions about figure images, which this text-only pipeline cannot read. **MMLongBench-Doc**: mostly charts and images across 7 domains, not research papers |
| What to measure first | **Retrieval only, with no LLM** | **Full answer evaluation**: Groq's free tier is ~200K tokens/day per model, about 30 questions/day at 5-8K tokens each. Retrieval also has to work first: if the evidence is not retrieved, no LLM can answer correctly |
| Matching evidence to chunks | **Overlapping 4-word sequences**, ≥50% of an evidence paragraph's sequences present | **Exact string match**: QASPER's text comes from a different extractor (S2ORC), which writes `BIBREF12` where the PDF has `[12]`, so exact matching would fail on correct retrievals. Control: evidence matched its own paper 41/41 and other papers 0/41 |
| Sample size | **30 papers / 107 questions** | **All 1,451 test questions**: each paper costs ~1 minute of CPU parsing and embedding. 30 papers is enough to compare settings, with the caveat that differences of 2-3 questions are within noise |

### 📊 Baseline (dense retrieval, chunk 2000/400, `bge-large-en-v1.5`, k=7)

| Parse coverage | hit@1 | hit@3 | hit@k (sent to LLM) | MRR |
| --- | --- | --- | --- | --- |
| 97.7% | 32.7% | 64.5% | 82.2% | 0.494 |

* **Parsing is not the bottleneck**: 97.7% of evidence paragraphs exist somewhere in the chunks.
* **Retrieval is**: in about 1 of 5 questions the LLM never sees the evidence. Misses were mostly short, generic questions ("What are their baselines?", "How big is the dataset?").

---

## 8. Out-of-Memory Crashes During Embedding

### 🚨 Problem

The evaluation crashed three times with exit code 139 and no Python error. Windows reported a native access violation inside `torch`, always while embedding the same 21-page paper. Separately, the Docling parsing loop died silently after ~25 papers.

### 💡 Root Cause

* **Embedding batch size**: embedding that paper's chunks one at a time worked, so the text was fine. sentence-transformers embeds 32 chunks per batch by default. Dense reference lists hit the 512-token limit, and 32 such chunks need over 1 GB of extra memory in `bge-large`. With ~3 GB of RAM free the allocation failed, and torch crashed instead of raising an error.
* **Memory build-up in one long parsing process**: the same paper parsed fine on its own (24 s), but failed as the 25th paper in one process.

### 🛠️ Fix

* `EMBED_BATCH_SIZE` setting, default **8**: about as fast on CPU and roughly a quarter of the peak memory. **This also protects the app**, whose upload endpoint uses the same embedding service.
* The evaluation parses each paper in its own short-lived process, so Docling's memory returns to the OS after every paper and a crash loses only that paper.

**Not chosen**: a smaller embedding model (e.g. `bge-small`) would also avoid the crash, but changes retrieval quality. That is a separate decision for the evaluation to make, not a side effect of a memory fix.

---

## 9. Hybrid Search (BM25 + Dense with Reciprocal Rank Fusion)

### 🚨 Problem

Dense (embedding) retrieval missed the evidence for 18% of QASPER questions, mostly short, generic ones. "How big is the test set?" has few distinctive words for an embedding to match, while the answer paragraph contains the literal words "test corpus" and "3084".

### 🛠️ Fix

* **BM25 keyword search** over the same chunks (`backend/app/services/keyword_search.py`): Okapi BM25 with the Lucene IDF, lowercase tokens, stopwords removed (including question words like *what* and *how*), naive plural folding (*datasets* → *dataset*).
* **Reciprocal Rank Fusion**: each chunk scores `1/(60 + rank)` summed over the dense and BM25 rankings (k = 60, the standard value from Cormack et al., 2009).
* References filtering and broad-question Abstract handling apply as before. `RETRIEVAL_MODE` (`dense` / `bm25` / `hybrid`) switches modes; default `hybrid`.

### 📊 Result (same 30 papers / 107 questions)

| Mode | hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | MRR | Table/figure hit@k (11 q) | Median latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense only | 32.7% | 64.5% | 75.7% | 82.2% | 78.5% | 0.494 | 90.9% | 86 ms |
| BM25 only | 25.2% | 57.0% | 68.2% | 77.6% | 71.8% | 0.429 | 63.6% | 0.1 ms |
| **Hybrid (RRF)** | **35.5%** | **69.2%** | **78.5%** | **85.0%** | **80.3%** | **0.533** | 90.9% | 91 ms |

* Hybrid is best on every metric, for ~5 ms extra per question.
* Per question it **fixed 6 misses and broke 3** (net +3 of 107). Fixed examples: "How big is the test set used for evaluating the proposed re-ranking approach?" and "Do the authors report only on English data?".
* BM25 alone is clearly worse, especially on tables (63.6% vs 90.9%), where numbers and symbols carry little keyword signal. That is why it is fused with dense retrieval rather than used on its own.
* 10 questions are missed by all three modes; these need a different fix.

### 🔁 Check against overfitting: 30 unseen papers

Hybrid was chosen by comparing three modes on the same test papers it was reported on, which slightly flatters the winner. To check that the choice generalises, the comparison was repeated on **30 different papers from QASPER's validation split** (89 questions) that had not been looked at before:

| Mode | hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | MRR | Table/figure hit@k (22 q) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense only | 32.6% | 56.2% | 68.5% | 73.0% | 63.9% | 0.467 | 77.3% |
| BM25 only | 23.6% | 49.4% | 60.7% | 73.0% | 61.4% | 0.389 | 63.6% |
| **Hybrid (RRF)** | 32.6% | 56.2% | 67.4% | **78.7%** | **71.1%** | **0.474** | 72.7% |

* **The main gain generalises, and is larger on unseen papers**: hit@k +5.7 points, recall@k +7.2 points. Hybrid fixed 8 misses and broke 3. The evidence reaches the LLM more often.
* **The ranking gain at the very top did not replicate**: hit@1 and hit@3 are unchanged on these papers, so "better top-3 ranking" is not claimed.
* Table questions dropped by one (17 → 16 of 22).
* **Scores vary by about 9 points between 30-paper samples** (dense hit@k 82.2% on one sample, 73.0% on the other), so single numbers are approximate. Comparisons between modes on the *same* papers are more reliable than absolute values.

**Protocol from here on**: changes are decided on the validation papers and only reported on the test papers, and fixes must be general techniques, never patches for individual evaluation questions.

### 🤔 Alternatives considered and why they were not chosen

| Alternative | Why not (for now) |
| --- | --- |
| `rank-bm25` package | Not updated since 2022 and ~100 lines; BM25 is a short formula, so writing it avoids a dependency and every line can be explained |
| Weighted score fusion (`α·dense + (1-α)·bm25`) | BM25 and cosine scores are on unrelated scales, so they need normalising, and α needs tuning per corpus. RRF uses ranks only and has one standard constant |
| Elasticsearch / OpenSearch for BM25 | A separate server to run and secure, for per-session indexes of tens to a few hundred chunks. BM25 in-process is microseconds |
| Learned sparse retrieval (SPLADE) | Another large model to load on CPU next to `bge-large` and Docling, right after memory problems on a 16 GB machine |
| LLM query expansion (multi-query, HyDE) | Costs LLM tokens on every question, against a ~200K tokens/day free tier |
| Cross-encoder reranker (e.g. `bge-reranker-base`) | The most promising next step for the remaining misses and for hit@1 (~33-36%), but it scores every (question, chunk) pair with a transformer, adding CPU latency per question. It should be measured with this evaluation before being adopted |

---

## 10. Answer Evaluation (LLM-as-Judge on QASPER)

### 🚨 Problem

Retrieval scores say whether the evidence reached the LLM, but not whether the answer is right. The app's keyword-overlap "grounding" score is a heuristic: it gave a correct answer 53%.

### 🛠️ What was built

`eval/qasper_answers.py` uses the 30 QASPER test papers already cached by the retrieval evaluation. It takes one answerable question per paper (one that every annotator answered), plus every question all annotators marked unanswerable: 32 questions in total. For each one it:

1. generates the answer with the app's real pipeline (hybrid retrieval, `gpt-oss-120b`), without writing to Postgres;
2. checks without an LLM: refusals, and whether every cited `[S#]` exists;
3. asks a judge LLM to grade **correctness** against QASPER's human answers, and **groundedness**: is every claim supported by the passages the app retrieved?
4. sanity-checks the judge by having it grade one human annotator's answer against another's.

Generations and judgments are cached, so hitting a rate limit loses nothing.

### 📊 Result (test split, 28 answerable + 4 unanswerable questions)

| Measure | Result |
| --- | --- |
| Correct | **85.7%** (24/28) |
| Partially correct / incorrect | 7.1% / 7.1% |
| Fully grounded (answers that were not refusals) | **92.0%** (23/25) |
| Not grounded | **0%** (0/25) |
| Refused although answerable | 10.7% (3/28) |
| Answers with a citation / citing a non-existent source | 88.0% / 0% |
| Correct when the evidence was retrieved / not retrieved | 87.0% (20/23) / 80.0% (4/5) |
| Judge sanity check (human vs human graded correct) | 80% (8/10) |
| Standard QASPER Answer-F1 | 0.121 |

* **No ungrounded answers**: every answer that made claims was fully or mostly supported by the retrieved passages. This is the property the project was built for.
* **The main weakness is over-caution, not hallucination**: both "incorrect" answers are refusals ("This information is not available..."). In one of them the evidence *was* retrieved, so the LLM declined to infer a Yes/No answer the passages supported.
* **The judge is not too strict**: it marks 80% of human-vs-human answers correct (QASPER annotators often disagree), and the system scores 85.7%. So the system's answers are about as close to the references as another human's.
* **Unanswerable questions are ambiguous**: the system refused 1 of 4. Of the 3 it answered, 2 were fully grounded inferences, e.g. "Do they evaluate only on English datasets?" → "Yes, only the English Ritter dataset [S2][S3]". QASPER marks a question unanswerable when the paper does not state the answer explicitly. With 4 questions this is indicative only.
* **The old heuristic separates grounded from not-fully-grounded answers only weakly** (0.76 vs 0.58 on average, with only 2 answers in the second group). It is kept in the UI as a rough signal and clearly labelled as such.

### 🐛 Found while building it

* **Citation format**: gpt-oss sometimes cites as `【S1†L1-L3】`. The citation cleaner did not recognise it, so those answers showed no usable citation. It now handles the line-marker variant (a model output format, so the fix applies to every user).
* **Groq free tier is 100 requests/day per model** (and 8K tokens/minute), not the 1,000/day reported by several guides. Evaluation size is planned around that, and the app's own use shares the same budget.
* **Refusals were first scored as "not grounded"**. A refusal makes no claims, so grounding and citations are now measured on non-refusal answers only. This changed "not grounded" from 7.1% to 0%: a scoring bug, not a system change.

### 🤔 Choices and the alternatives not taken

| Decision | Chosen | Not chosen, and why |
| --- | --- | --- |
| Judge model | **`qwen3.8-27b`**, a different model family from the generator | **`gpt-oss-20b`/`-120b`**: models tend to rate their own family's answers favourably. **A paid frontier model**: no budget; the sanity check shows Qwen is usable |
| Main correctness metric | **LLM judge** (correct / partial / incorrect) | **QASPER Answer-F1** alone: token overlap with short reference answers, so a correct, explained, cited answer scores ~0.12. Still reported for comparison with the literature |
| Grounding metric | **One combined judge call** per question (correctness + groundedness) | **RAGAS**: faithfulness alone makes several LLM calls per question (claim extraction, then verification), which would exhaust 100 requests/day on a handful of questions, and it adds a dependency |
| Question selection | **One fully-answerable question per paper** | **All 107 answerable questions**: over the daily request limit; one per paper also spreads the sample across 30 papers instead of a few long ones. Questions where annotators disagree on answerability are excluded |
| Refusal check | **Exact refusal sentence** from the prompt, no LLM | **Judge-detected refusals**: costs requests; the prompt fixes the wording, so string matching is exact |

### Next candidate

The over-caution finding points at the generation prompt ("If the answer is not contained within the sources, say...") being applied too strictly to Yes/No questions. Following the protocol in section 9, any prompt change must be decided on validation papers and confirmed on test papers, since 3 refusals out of 28 is a small sample.

---

## 11. How Much to Trust These Numbers (Sample Size and Constraints)

### 🚨 Problem

Every result above comes from tens of questions, not thousands. A single percentage such as "85.7% correct" hides how much it could move with a different sample.

### 🛠️ What was added

Every report now shows a **95% range** (Wilson score interval) next to each rate. That is the range the true rate likely lies in, given the sample size.

| Result | Measured | 95% range |
| --- | --- | --- |
| Correct answers (test) | 85.7% (24/28) | 68%-94% |
| Fully grounded answers (test) | 92.0% (23/25) | 75%-98% |
| Ungrounded answers (test) | 0% (0/25) | 0%-13% |
| Hybrid retrieval hit@k, test | 85.0% (91/107) | 77%-91% |
| Dense retrieval hit@k, test | 82.2% (88/107) | 74%-88% |
| Hybrid retrieval hit@k, unseen validation | 78.7% (70/89) | 69%-86% |
| Dense retrieval hit@k, unseen validation | 73.0% (65/89) | 63%-81% |

### 📌 What can and cannot be claimed

* **Can claim**: answers are usually correct (at least ~68%) and rarely ungrounded (at most ~13% even in the worst case, 0 observed), and hybrid retrieval helps in the same direction on two independent paper samples.
* **Cannot claim**: an exact accuracy, or that hybrid is *significantly* better than dense. The ranges overlap. Pooling both samples, hybrid fixed 14 questions and broke 6. A sign test on those 20 changed questions gives p ≈ 0.12 (two-sided), which is suggestive but not significant at 0.05. Hybrid is kept because it is consistently in the right direction, cheap (~5 ms), and a standard technique, not because it is proven better.

### ⚙️ Why the samples are small

| Constraint | Effect |
| --- | --- |
| Groq free tier: **100 requests/day per model**, 8K tokens/minute | Answer evaluation is limited to ~30-40 questions per day; the app's own use shares the budget |
| **CPU-only laptop** | Docling parsing and `bge-large` embedding take ~1 minute per paper |
| **16 GB RAM** shared with other applications | Caused out-of-memory crashes (section 8); embedding batches were reduced |
| **No budget for a paid judge** | A free open model judges, checked against human-vs-human grading |

The scripts are built to scale without code changes: everything is cached and resumable, and sample size is a command-line flag. With a paid API key or a GPU, the same evaluation can run on all 1,451 QASPER test questions.

### 🏢 What a production evaluation would add

* **Hundreds to thousands of questions from real users**, collected in production and labelled by domain experts, across the document types the system will actually see. QASPER covers NLP papers only.
* **Judge calibration**: measure how often the judge agrees with human labels on a sample before trusting it at scale.
* **Pass/fail thresholds tied to the use case** (for example ≥95% grounded, ≤2% ungrounded claims), checked automatically on every change, like the unit tests in CI.
* **Live monitoring**: refusal rate, user feedback, p95 latency and cost per question over time.

---

## 12. Several Users at Once, and Logs to Debug Them

### 🚨 Problem

Before sharing the app with 2-3 friends, two questions had to be answered: does one person's upload or question slow down everyone else, and when something goes wrong for one of them, can it be found in the logs?

### 🔍 Root Causes

1. **One slow request froze the whole server.** `/chat` and `/ingest` were `async def`, but everything inside them blocks: Docling parsing, embedding, FAISS and the Groq call. In an `async def`, blocking code holds the server's only event loop, so no other request runs until it returns. Measured with a test that replaces the slow work with a 1.5 s sleep:
   * 3 users asking at the same time took **4.5 s**, because the questions ran one after another.
   * `/health` waited until another user's chat had finished.
   * A 1-minute PDF upload therefore froze the app for everybody for that minute.
2. **Session ids were unchecked file paths.** The session id is used as a folder name (`faiss_<id>`), and the server accepted any value from the client. An id like `../../x` could read, write or delete outside the index folder.
3. **Session ids were short.** 8 hex characters (32 bits). The session id is what keeps one user's private papers apart from another's.
4. **Every question reloaded the index.** FAISS was loaded from disk and the BM25 index rebuilt on every question.
5. **Groq errors became a bare 500.** With the free tier shared by everyone (8K tokens/minute), hitting the limit showed users "Internal Server Error".
6. **Logs could not be traced per user.** Plain lines with no request id or timings, so two users' log lines were mixed with no way to separate them. The query-rewrite line also printed the user's question.

### 🛠️ Solution

| Change | How |
| --- | --- |
| Blocking work off the event loop | `/chat` is a plain `def`, which FastAPI runs in its thread pool. `/ingest` reads the upload asynchronously, then parses and embeds in `run_in_threadpool` |
| One turn per session at a time | A per-session lock (`app/core/concurrency.py`): a second question in the same chat waits for the first, so the conversation memory stays in order. Different users never wait for each other |
| Limit on memory-heavy uploads | A semaphore, `MAX_CONCURRENT_INGESTIONS=1`. Parsing + embedding is the app's memory peak (section 8), so a second upload waits for a free slot instead of risking an out-of-memory crash. Chat is not limited |
| No deadlock | Uploads take the session lock first, then the global slot. Chat only takes the session lock, so no cycle is possible |
| Safe session ids | Only `[A-Za-z0-9_-]{1,64}` is accepted, at the API (422/400) and again where the path is built. New sessions get a full random UUID (122 bits) |
| Index cache | The 8 most recently used session indexes stay in RAM (`INDEX_CACHE_SIZE`). An upload appends to a fresh copy, then swaps it in, so a question being answered at the same time is unaffected |
| Clear errors | Groq rate limit → **429** "please wait a minute and ask again". Groq outage → **503**. Anything unexpected → **500** with the request id, and the traceback goes to the log, not to the user |
| Request ids in logs | A middleware gives each request an id, puts it on every log line of that request (a context variable, which also reaches worker threads) and returns it in `X-Request-ID`. The UI shows it with errors, so a friend can report "request id 5b2352111fdc" |
| Timings per answer | One line per answer: `rewrite_ms`, `retrieve_ms`, `llm_ms`, `total_ms`, chunks, citations, refused. Per upload: time waited for a slot, embedding time, total time |
| Privacy | Logs hold metadata only. Questions, answers and PDF text stay in the session and in Postgres. The query-rewrite line moved to DEBUG |
| Log files | Console plus `logs/backend.log`, rotating 3 x 5 MB so the disk cannot fill. `LOG_FORMAT=json` for log tools |

### 📈 Results

* **Tests** (`backend/tests/test_concurrency.py`, 14 new tests, 44 in total). The first two failed on the old code and pass now:
  * `/health` answers while another user's chat is running.
  * 3 users' questions run in parallel, under 3 s instead of 4.5 s.
  * Turns of one session never overlap.
  * Unsafe session ids are rejected.
  * Groq errors map to 429/503.
  * Unexpected errors return the request id.
  * Log lines carry their request's id.
  * The cache drops the least recently used session.
* **Real server**: two users uploaded at the same time while `/health` was probed every 0.5 s. The real Docling parser and Groq calls were used, but with the small `all-MiniLM-L6-v2` embedding model, because only 1.5 GB of RAM was free.

| What was checked | Result |
| --- | --- |
| Second upload waited for the first | yes, 18.6 s (logged as `ingest waited 18.6s`) |
| `/health` during both uploads | median **3 ms**, worst 1.4 s (was: blocked for the whole upload) |
| Questions from users A and B at once | 1.8 s and 2.2 s, overlapping |
| User C with no papers | answered in 19 ms while A and B waited for Groq |
| Isolation | user B's answer cited only user B's paper |
| Session id `../../x` | rejected, HTTP 422 |

The worst `/health` time of 1.4 s comes from Docling using every CPU core while it parses. Requests are still served, just more slowly while a parse runs.

### 🧭 Choices and Alternatives

| Option | Decision | Why |
| --- | --- | --- |
| Thread pool for blocking endpoints | **Chosen** | One-line change per endpoint, standard FastAPI practice; 40 threads are far more than 2-3 users need |
| Several uvicorn worker processes | Not chosen | Each process loads its own models (~2-3 GB with Docling + bge-large), too much for 16 GB. Conversation memory and the cache would not be shared either |
| Async Groq client (`ainvoke`) | Not chosen | Would need the whole pipeline to be async; FAISS and embeddings would still block. Threads give the same result here |
| One global lock around everything | Not chosen | Simplest, but it is the old behaviour: users wait for each other |
| Job queue (Celery/RQ + Redis) for uploads | Next step at larger scale | Uploads would survive a browser refresh and could show progress, but it adds a broker and a worker process. It becomes worth it when uploads queue up regularly |
| structlog / loguru | Not chosen | The standard library covers request ids, rotation and JSON in ~50 lines, with no new dependency |
| Tracing (Langfuse) | Phase 4 | Request ids and timings answer "what happened to this request"; tracing adds the prompts and LLM calls per step, which needs consent from users |

### ⚠️ Known Limits

* **One process only**: conversation memory, locks and the cache live in the server process. A restart forgets the chat memory (the indexes on disk survive).
* **The Groq free tier is shared by everyone**: about 100 answers per day in total, and two long questions in the same minute can hit the per-minute limit (the user now sees "please wait a minute").
* **The session id is the only access control**: anyone who has an id can ask about that session's papers. Logins come with deployment in Phase 4.

