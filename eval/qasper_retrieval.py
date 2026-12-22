"""
Retrieval evaluation on QASPER (allenai/qasper, CC-BY-4.0). No LLM calls.

For a fixed random sample of QASPER papers this script:
  1. downloads each paper's PDF from arXiv,
  2. runs it through the app's real ingestion code (Docling parser + chunker),
  3. embeds the chunks with the app's embedding model into a per-paper FAISS index
     (one paper per index, like one upload per session in the app),
  4. asks every answerable QASPER question through the app's real retrieve(),
  5. checks whether the retrieved chunks contain the evidence paragraphs that
     QASPER's human annotators marked.

Each step is cached under eval/data/, so re-running with different retrieval
settings only repeats step 4-5. Changing CHUNK_SIZE / CHUNK_OVERLAP / the
embedding model re-does step 3 (the cache key includes them).

Run from the repo root:
    python eval/qasper_retrieval.py                 # 30 papers, seed 42
    python eval/qasper_retrieval.py --papers 5      # quick smoke run
"""
import argparse
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import pandas as pd  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

DATA_DIR = ROOT / "eval" / "data"
RESULTS_DIR = ROOT / "eval" / "results"
CUTOFFS = (1, 3, 5)
SHINGLE = 4          # words per n-gram when matching evidence to chunks
FOUND_THRESHOLD = 0.5  # share of an evidence paragraph's n-grams that must be in the chunk(s)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson score interval for a proportion k/n (well-behaved for small n and rates near 0/100%)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


# --------------------------------------------------------------------------- #
# Text matching
# --------------------------------------------------------------------------- #
# QASPER's text comes from S2ORC, which replaces citations, maths and references
# with placeholders. The PDF text has "[12]" or "Smith et al. (2019)" instead.
_PLACEHOLDERS = re.compile(r"\b(?:BIBREF|INLINEFORM|DISPLAYFORM|TABREF|FIGREF|SECREF)\d*\b")
_FLOAT_PREFIX = re.compile(r"^\s*FLOAT SELECTED:\s*")


def normalize_tokens(text: str) -> list:
    text = _PLACEHOLDERS.sub(" ", text)
    text = text.replace("-\n", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())


def shingles(tokens: list) -> set:
    if len(tokens) < SHINGLE:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + SHINGLE]) for i in range(len(tokens) - SHINGLE + 1)}


def coverage(evidence_shingles: set, chunk_shingles: set) -> float:
    if not evidence_shingles:
        return 0.0
    return len(evidence_shingles & chunk_shingles) / len(evidence_shingles)


# --------------------------------------------------------------------------- #
# Data: QASPER sample, PDFs, parsed blocks, indexes
# --------------------------------------------------------------------------- #
def load_sample(split: str, n_papers: int, seed: int) -> pd.DataFrame:
    path = hf_hub_download(
        "allenai/qasper", f"qasper/{split}/0000.parquet",
        repo_type="dataset", revision="refs/convert/parquet",
    )
    df = pd.read_parquet(path)
    ids = sorted(df["id"].tolist())
    chosen = set(random.Random(seed).sample(ids, min(n_papers, len(ids))))
    return df[df["id"].isin(chosen)].sort_values("id").reset_index(drop=True)


def download_pdf(paper_id: str) -> Path:
    path = DATA_DIR / "pdfs" / f"{paper_id}.pdf"
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        f"https://arxiv.org/pdf/{paper_id}",
        headers={"User-Agent": "multipdf-agent-eval/1.0 (research evaluation script)"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"arXiv did not return a PDF for {paper_id}")
    path.write_bytes(data)
    time.sleep(3)  # arXiv asks automated clients to wait ~3 s between requests
    return path


def parse_pdf(paper_id: str, pdf_path: Path) -> dict:
    """Runs the app's parser; caches blocks + summary as JSON."""
    cache = DATA_DIR / "parsed" / f"{paper_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from app.services.pdf_parser import pdf_parser_service

    file_bytes = pdf_path.read_bytes()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        parsed, summary = pdf_parser_service.process_pdf_file(file_bytes, f"{paper_id}.pdf", tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    out = {"summary": summary.model_dump(), "blocks": [asdict(b) for b in parsed.blocks]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def blocks_from_cache(parsed: dict):
    from app.services.document_blocks import Block, Box
    return [
        Block(text=b["text"], kind=b["kind"], section=b["section"], group=b["group"],
              boxes=[Box(page=x["page"], bbox=tuple(x["bbox"])) for x in b["boxes"]])
        for b in parsed["blocks"]
    ]


def build_index(paper_id: str, parsed: dict, index_key: str):
    from langchain_community.vectorstores import FAISS
    from app.services.chunker import chunker_service
    from app.services.embedding import embedding_service

    embeddings = embedding_service.get_embeddings()
    path = DATA_DIR / "indexes" / index_key / paper_id
    if (path / "index.faiss").exists():
        return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
    chunks = chunker_service.chunk_blocks(
        blocks_from_cache(parsed),
        meta={"source": f"{paper_id}.pdf", "doc_id": parsed["summary"]["doc_id"], "parser": parsed["summary"]["parser"]},
    )
    db = FAISS.from_documents(chunks, embeddings)
    path.mkdir(parents=True, exist_ok=True)
    db.save_local(str(path))
    return db


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def gold_annotations(answers: dict) -> list:
    """One list of evidence paragraphs per annotator who found the question answerable."""
    out = []
    for ans in answers["answer"]:
        if ans["unanswerable"]:
            continue
        evidence = [e for e in ans["evidence"] if e and e.strip()]
        if evidence:
            out.append(evidence)
    return out


def evaluate_question(question: str, annotations: list, db, all_chunk_shingles: set):
    from app.core.config import settings
    from app.services.rag_engine import RAGEngineService
    from app.services.vector_store import vector_store_service

    broad = RAGEngineService.is_broad_summary_query(question)
    k = settings.SEARCH_TOP_K if broad else settings.RETRIEVAL_K
    started = time.perf_counter()
    docs = vector_store_service.retrieve(db, question, k=k, broad=broad)
    latency_ms = (time.perf_counter() - started) * 1000
    doc_shingles = [shingles(normalize_tokens(d.page_content)) for d in docs]

    best = None  # QASPER convention: score against the best-matching annotator
    for evidence in annotations:
        ev = []
        for paragraph in evidence:
            is_float = bool(_FLOAT_PREFIX.match(paragraph))
            ev.append((shingles(normalize_tokens(_FLOAT_PREFIX.sub("", paragraph))), is_float, paragraph))

        def found_within(n):
            union = set().union(*doc_shingles[:n]) if n else set()
            return [coverage(s, union) >= FOUND_THRESHOLD for s, _, _ in ev]

        first_rank = None
        for rank in range(1, len(docs) + 1):
            if any(found_within(rank)):
                first_rank = rank
                break
        found_at_k = found_within(len(docs))
        scores = {
            "parse_coverage": sum(coverage(s, all_chunk_shingles) >= FOUND_THRESHOLD for s, _, _ in ev) / len(ev),
            "hit": {n: any(found_within(n)) for n in CUTOFFS},
            "hit_at_k": any(found_at_k),
            "recall_at_k": sum(found_at_k) / len(ev),
            "rr": 1.0 / first_rank if first_rank else 0.0,
            "evidence": [p[:200] for _, _, p in ev],
        }
        if best is None or (scores["recall_at_k"], scores["rr"]) > (best["recall_at_k"], best["rr"]):
            best = scores

    # Evidence type depends only on the annotations, never on what was retrieved
    any_float = any(_FLOAT_PREFIX.match(p) for evidence in annotations for p in evidence)
    return {
        "question": question,
        "evidence_type": "table/figure" if any_float else "text",
        "broad": broad,
        "k": k,
        "latency_ms": round(latency_ms, 1),
        "retrieved_sections": [d.metadata.get("section", "") for d in docs],
        **best,
    }


def summarize(rows: list) -> dict:
    def block(subset):
        if not subset:
            return {}
        out = {"questions": len(subset)}
        for n in CUTOFFS:
            out[f"hit@{n}"] = round(sum(r["hit"][n] for r in subset) / len(subset), 3)
        hits = sum(r["hit_at_k"] for r in subset)
        out["hit@k (sent to LLM)"] = round(hits / len(subset), 3)
        out["hit@k_95ci"] = wilson_interval(hits, len(subset))
        out["recall@k"] = round(statistics.mean(r["recall_at_k"] for r in subset), 3)
        out["mrr"] = round(statistics.mean(r["rr"] for r in subset), 3)
        out["parse_coverage"] = round(statistics.mean(r["parse_coverage"] for r in subset), 3)
        return out

    return {
        "overall": block(rows),
        "text_evidence": block([r for r in rows if r["evidence_type"] == "text"]),
        "table_figure_evidence": block([r for r in rows if r["evidence_type"] == "table/figure"]),
        "retrieval_latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows), 1) if rows else None,
    }


def write_report(summary: dict, rows: list, meta: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "questions": rows}, indent=2), encoding="utf-8"
    )

    def table(title, s):
        if not s:
            return ""
        keys = [k for k in s if k not in ("questions", "hit@k_95ci")]
        lo, hi = s["hit@k_95ci"]
        return (f"### {title} ({s['questions']} questions)\n\n| " + " | ".join(keys) + " |\n|"
                + "---|" * len(keys) + "\n| " + " | ".join(f"{s[k]:.1%}" if k != "mrr" else f"{s[k]:.3f}" for k in keys)
                + f" |\n\n95% range for hit@k: {lo:.0%} to {hi:.0%}\n\n")

    misses = [r for r in rows if not r["hit_at_k"]][:15]
    md = [
        f"# QASPER retrieval evaluation: `{name}`\n",
        f"- Papers: {meta['papers']} (QASPER {meta['split']} split, seed {meta['seed']}); "
        f"answerable questions with evidence: {len(rows)}; skipped (unanswerable / no evidence): {meta['skipped_questions']}",
        f"- Settings: chunk_size={meta['chunk_size']}, overlap={meta['chunk_overlap']}, "
        f"embedding={meta['embedding_model']}, retrieval_mode={meta['retrieval_mode']}, "
        f"k={meta['retrieval_k']} (broad questions: {meta['search_top_k']})",
        f"- PDFs failed to download/parse: {meta['failed_papers'] or 'none'}",
        f"- Median retrieval latency: {summary['retrieval_latency_ms_p50']} ms per question\n",
        "**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators "
        "marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share "
        "of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. "
        "*parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below "
        "100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* "
        "(Wilson interval) is where the true rate likely lies given the sample size.\n",
        table("Overall", summary["overall"]),
        table("Evidence in text", summary["text_evidence"]),
        table("Evidence in a table or figure", summary["table_figure_evidence"]),
        "## Sample of misses (no evidence in any retrieved chunk)\n",
    ]
    for r in misses:
        md.append(f"- **{r['question'].strip()}**  \n  evidence: _{r['evidence'][0][:160]}..._  \n"
                  f"  retrieved sections: {', '.join(dict.fromkeys(r['retrieved_sections']))}\n")
    path = RESULTS_DIR / f"{name}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--name", default="retrieval_baseline", help="report file name in eval/results/")
    ap.add_argument("--parse-paper", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.parse_paper:
        # Child process: download + Docling parse one paper, then exit.
        parse_pdf(args.parse_paper, download_pdf(args.parse_paper))
        return

    sample = load_sample(args.split, args.papers, args.seed)

    # Each paper is parsed in its own short-lived process. Docling's memory then
    # goes back to the OS after every paper (a single long-running parse process
    # died silently after ~25 papers), and a crash only loses that one paper.
    for i, paper in enumerate(sample.itertuples(), start=1):
        if (DATA_DIR / "parsed" / f"{paper.id}.json").exists():
            continue
        print(f"[parse {i}/{len(sample)}] {paper.id}  {paper.title[:70]}", flush=True)
        for attempt in (1, 2):
            result = subprocess.run([sys.executable, "-X", "faulthandler", __file__, "--parse-paper", paper.id])
            if result.returncode == 0:
                break
            print(f"   parse attempt {attempt} failed (exit code {result.returncode})", flush=True)

    from app.core.config import settings

    index_key = f"{settings.PRIMARY_EMBED_MODEL.replace('/', '_')}_cs{settings.CHUNK_SIZE}_ov{settings.CHUNK_OVERLAP}"
    rows, failed, skipped = [], [], 0

    for i, paper in enumerate(sample.itertuples(), start=1):
        print(f"[{i}/{len(sample)}] {paper.id}  {paper.title[:70]}", flush=True)
        cache = DATA_DIR / "parsed" / f"{paper.id}.json"
        if not cache.exists():
            print("   failed: not parsed (download or parse error)", flush=True)
            failed.append(paper.id)
            continue
        try:
            parsed = json.loads(cache.read_text(encoding="utf-8"))
            db = build_index(paper.id, parsed, index_key)
        except Exception as e:
            print(f"   failed: {e}", flush=True)
            failed.append(paper.id)
            continue
        all_chunk_shingles = set()
        for d in db.docstore._dict.values():
            all_chunk_shingles |= shingles(normalize_tokens(d.page_content))

        qas = paper.qas
        for question, answers in zip(qas["question"], qas["answers"]):
            annotations = gold_annotations(answers)
            if not annotations:
                skipped += 1
                continue
            row = evaluate_question(question, annotations, db, all_chunk_shingles)
            row["paper_id"] = paper.id
            rows.append(row)

    summary = summarize(rows)
    meta = {
        "split": args.split, "seed": args.seed, "papers": len(sample) - len(failed),
        "failed_papers": failed, "skipped_questions": skipped,
        "chunk_size": settings.CHUNK_SIZE, "chunk_overlap": settings.CHUNK_OVERLAP,
        "embedding_model": settings.PRIMARY_EMBED_MODEL,
        "retrieval_k": settings.RETRIEVAL_K, "search_top_k": settings.SEARCH_TOP_K,
        "retrieval_mode": settings.RETRIEVAL_MODE,
    }
    report = write_report(summary, rows, meta, args.name)
    print(json.dumps(summary, indent=2))
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
