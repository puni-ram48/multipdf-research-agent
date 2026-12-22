# Evaluation

## Retrieval on QASPER (no LLM, free to run)

[QASPER](https://huggingface.co/datasets/allenai/qasper) (CC-BY-4.0) contains questions about NLP research papers. They were written by people who had read only the title and abstract, then answered by other NLP practitioners, who marked the paragraphs, tables or figures that contain the answer.

`qasper_retrieval.py` checks one thing: **for each question, do the chunks the app retrieves contain the paragraphs the annotators marked?** It uses the app's real code: the Docling parser, chunker, embedding model and `retrieve()`. No LLM is called, so it costs nothing and has no rate limits.

```bash
python eval/qasper_retrieval.py              # 30 papers from the test split, seed 42
python eval/qasper_retrieval.py --papers 5   # quick run
```

Results are written to `eval/results/<name>.md` (readable report) and `.json` (every question). To compare retrieval modes on the same questions:

```bash
RETRIEVAL_MODE=dense  python eval/qasper_retrieval.py --name retrieval_dense
RETRIEVAL_MODE=bm25   python eval/qasper_retrieval.py --name retrieval_bm25
RETRIEVAL_MODE=hybrid python eval/qasper_retrieval.py --name retrieval_hybrid
```

(PowerShell: `$env:RETRIEVAL_MODE="hybrid"; python eval/qasper_retrieval.py --name retrieval_hybrid`)

Use `--split validation` to make decisions, and the test split (the default) to report them. Results for both are summarised in `OPTIMIZATIONS.md`, section 9. Hybrid is the default: on unseen validation papers its hit@k is 78.7%, against 73.0% for dense alone. Downloads and caches live in `eval/data/`, which is gitignored. A second run reuses the parsed papers, and the indexes too, unless the chunk size, overlap or embedding model changed.

### How evidence is matched

QASPER's paper text comes from a different extractor (S2ORC) than the app (Docling), so the two never match character for character. For example, citations appear as `BIBREF12` in QASPER and as `[12]` in the PDF. The script lowercases both texts, removes the placeholders, and splits them into overlapping 4-word sequences. An evidence paragraph counts as found when at least 50% of its 4-word sequences appear in the retrieved chunks.

As a control, each paper's evidence was matched against other papers' chunks: 0 of 41 paragraphs matched there, while 41 of 41 matched against the correct paper's chunks.

### Metrics

| Metric | Meaning |
| --- | --- |
| hit@n | The top n chunks contain at least one evidence paragraph |
| hit@k (sent to LLM) | Same, for all chunks the app sends to the LLM (k = `RETRIEVAL_K`, or `SEARCH_TOP_K` for broad questions) |
| recall@k | Share of the evidence paragraphs found in those chunks |
| MRR | Average of 1 / rank of the first chunk with evidence |
| parse_coverage | Share of evidence paragraphs that exist anywhere in the parsed chunks. Below 100% means text was lost during PDF parsing, before retrieval |

Unanswerable questions, and annotations without evidence, are skipped because there is nothing to retrieve. With several annotators, the best-matching annotator is used, following the QASPER convention.

### Caveats

- PDFs are downloaded from arXiv's latest version, which can differ slightly from the version QASPER annotated.
- The sample is 30 papers, which is enough to compare settings but not a full benchmark score. Absolute scores differ by ~9 points between two 30-paper samples, so compare modes on the same papers.
- QASPER contains NLP papers only.
- When several annotators answered a question, *parse_coverage* is taken from the annotator that best matches the retrieved chunks, so it can differ slightly between modes.

## Answers on QASPER (uses the LLM)

`qasper_answers.py` reuses the papers cached by the retrieval evaluation (run that first). It takes one fully-answerable question per paper, plus every question all annotators marked unanswerable. It generates answers with the app's real pipeline, then grades them:

| Measure | How |
| --- | --- |
| Correctness | Judge LLM (`qwen/qwen3.8-27b`, a different family from the generator) vs QASPER's human answers: correct / partially correct / incorrect |
| Groundedness | Same judge call: is every claim supported by the passages the app retrieved? Measured on answers that are not refusals |
| Refusals | Exact match on the refusal sentence the prompt prescribes (no LLM) |
| Citations | Every `[S#]` must point to a retrieved passage (no LLM) |
| Judge sanity check | The judge grades one human annotator's answer against another's |
| Answer-F1 | QASPER's standard token-overlap score, for comparison only (it penalises long answers) |

```bash
python eval/qasper_answers.py                     # 30 test papers, ~32 questions
python eval/qasper_answers.py --max-questions 3   # smoke test
```

It needs `GROQ_API_KEY`. Groq's free tier allows 100 requests/day per model, and a full run uses ~32 generator and ~41 judge requests. Generations and judgments are cached in `eval/data/`, so a run stopped by the daily limit continues where it left off.

