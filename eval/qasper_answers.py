"""
Answer evaluation on QASPER: are the app's answers correct and grounded?

Uses the papers already downloaded, parsed and indexed by qasper_retrieval.py.
For each paper in the sample it picks one answerable question (every annotator
answered it), plus every question that all annotators marked unanswerable, then:

  1. generates the answer with the app's real pipeline
     (hybrid retrieval + settings.LLM_MODEL, no Postgres writes),
  2. checks, without an LLM: refusals, and whether the cited [S#] labels exist,
  3. asks a judge LLM from a different model family (settings-independent
     JUDGE_MODEL, default qwen/qwen3.8-27b) to grade
       - correctness against QASPER's human reference answers,
       - groundedness: is every claim supported by the passages the app retrieved,
  4. sanity-checks the judge: it grades one human annotator's answer against
     another's, which should mostly come out correct.

Every generation and judgment is cached under eval/data/, so if Groq's daily
limit is hit (100 requests/day per model on the free tier), the next run
continues where this one stopped.

Run from the repo root (needs GROQ_API_KEY):
    python eval/qasper_answers.py
"""
import argparse
import json
import random
import re
import statistics
import string
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

from qasper_retrieval import (  # noqa: E402
    DATA_DIR, FOUND_THRESHOLD, RESULTS_DIR, _FLOAT_PREFIX, build_index, coverage,
    load_sample, normalize_tokens, shingles, wilson_interval,
)

JUDGE_MODEL = "qwen/qwen3.8-27b"
REFUSAL = "not available in the provided research papers"
SANITY_CHECKS = 10

JUDGE_PROMPT = """You are grading an answer produced by a question-answering system over a research paper.

Question: {question}

Reference answers written by human annotators (they may differ; matching any one of them is enough):
{references}

Passages the system retrieved and was allowed to use:
{passages}

System answer:
{answer}

Grade two things.
1. correctness: does the system answer agree with the reference answers?
   - "correct": contains the key information of at least one reference answer and nothing contradicting it
   - "partially_correct": some but not all of the key information, or correct overall with a wrong detail
   - "incorrect": misses or contradicts the reference answers, or says the information is not available
   Extra detail beyond the references is fine as long as it does not contradict them.
2. grounded: is every factual claim in the system answer supported by the passages above?
   - "yes": all claims are supported
   - "partly": most claims are supported, but at least one is not
   - "no": the main claims are not supported
   Judge grounding only against the passages, not against the references or your own knowledge.

Reply with JSON only:
{{"correctness": "correct|partially_correct|incorrect", "grounded": "yes|partly|no", "unsupported_claims": ["..."], "reason": "one or two sentences"}}"""


class DailyLimitReached(Exception):
    pass


# --------------------------------------------------------------------------- #
# Questions and references
# --------------------------------------------------------------------------- #
def reference_text(ans: dict) -> str:
    if ans["unanswerable"]:
        return "Unanswerable"
    if ans["yes_no"] is not None:
        return "Yes" if ans["yes_no"] else "No"
    if ans["free_form_answer"]:
        return ans["free_form_answer"].strip()
    return "; ".join(s.strip() for s in ans["extractive_spans"] if s.strip())


def select_questions(sample, seed: int) -> list:
    rng = random.Random(seed)
    selected = []
    for paper in sample.itertuples():
        qas = paper.qas
        answerable, unanswerable = [], []
        for qid, question, answers in zip(qas["question_id"], qas["question"], qas["answers"]):
            annotations = list(answers["answer"])
            flags = [a["unanswerable"] for a in annotations]
            item = {
                "paper_id": paper.id, "question_id": qid, "question": question.strip(),
                "references": [reference_text(a) for a in annotations if not a["unanswerable"]],
                "annotations": annotations,
            }
            if flags and all(flags):
                unanswerable.append({**item, "kind": "unanswerable"})
            elif flags and not any(flags) and any(item["references"]):
                answerable.append({**item, "kind": "answerable"})
        if answerable:
            selected.append(rng.choice(answerable))
        selected.extend(unanswerable)
    return selected


# --------------------------------------------------------------------------- #
# Checks that need no LLM
# --------------------------------------------------------------------------- #
def citation_check(answer: str, n_sources: int) -> dict:
    cited = [int(n) for n in re.findall(r"\[S(\d+)\]", answer)]
    return {"has_citation": bool(cited), "invalid_citations": sorted({c for c in cited if not 1 <= c <= n_sources})}


def is_refusal(answer: str) -> bool:
    return REFUSAL in answer.lower()


def _squad_normalize(text: str) -> list:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def answer_f1(prediction: str, references: list) -> float:
    """QASPER's standard token-level F1 (max over references). Penalises long answers by design."""
    pred = _squad_normalize(re.sub(r"\[S\d+\]", " ", prediction))
    best = 0.0
    for ref in references:
        gold = _squad_normalize(ref)
        common = sum((Counter(pred) & Counter(gold)).values())
        if not pred or not gold or common == 0:
            continue
        p, r = common / len(pred), common / len(gold)
        best = max(best, 2 * p * r / (p + r))
    return best


def evidence_retrieved(annotations: list, context: str) -> bool:
    """Same test as qasper_retrieval.py: did the chunks sent to the LLM contain any marked evidence?"""
    ctx = shingles(normalize_tokens(context))
    for ann in annotations:
        for paragraph in ann["evidence"]:
            ev = shingles(normalize_tokens(_FLOAT_PREFIX.sub("", paragraph)))
            if ev and coverage(ev, ctx) >= FOUND_THRESHOLD:
                return True
    return False


# --------------------------------------------------------------------------- #
# LLM calls (cached)
# --------------------------------------------------------------------------- #
def _raise_if_daily_limit(err: Exception) -> None:
    msg = str(err).lower()
    if "per day" in msg or "rpd" in msg or "tpd" in msg:
        raise DailyLimitReached(str(err)[:300]) from err


def generate(item: dict, index_key: str) -> dict:
    from app.services.rag_engine import rag_engine_service

    cache = DATA_DIR / "answers" / index_key / f"{item['question_id']}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    parsed = json.loads((DATA_DIR / "parsed" / f"{item['paper_id']}.json").read_text(encoding="utf-8"))
    db = build_index(item["paper_id"], parsed, index_key)
    started = time.perf_counter()
    try:
        response, docs = rag_engine_service.answer_with_index(
            db, f"eval-{item['question_id']}", item["question"], persist=False
        )
    except Exception as e:
        _raise_if_daily_limit(e)
        raise
    out = {
        "answer": response.answer,
        "context": rag_engine_service.format_context(docs),
        "n_sources": len(docs),
        "heuristic_grounding": response.faithfulness_score,
        "latency_s": round(time.perf_counter() - started, 2),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def _judge_llm():
    from langchain_groq import ChatGroq
    from app.core.config import settings

    return ChatGroq(model=JUDGE_MODEL, temperature=0, api_key=settings.GROQ_API_KEY,
                    max_retries=6, request_timeout=120)


def judge(cache_name: str, question: str, references: list, passages: str, answer: str, llm) -> dict:
    from langchain_core.messages import HumanMessage

    cache = DATA_DIR / "judgments" / JUDGE_MODEL.replace("/", "_") / f"{cache_name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    prompt = JUDGE_PROMPT.format(
        question=question,
        references="\n".join(f"- {r}" for r in references),
        passages=passages,
        answer=answer,
    )
    try:
        raw = str(llm.invoke([HumanMessage(content=prompt)]).content)
    except Exception as e:
        _raise_if_daily_limit(e)
        raise
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        verdict = {}
    verdict = {
        "correctness": verdict.get("correctness", "unparsed"),
        "grounded": verdict.get("grounded", "unparsed"),
        "unsupported_claims": verdict.get("unsupported_claims", []),
        "reason": verdict.get("reason", raw[:300]),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(verdict), encoding="utf-8")
    return verdict


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def pct(n: int, d: int) -> str:
    """'85.7% (24/28, 95% range 69-94%)': the range shows how much a small sample can be trusted."""
    if not d:
        return "n/a"
    lo, hi = wilson_interval(n, d)
    return f"{n / d:.1%} ({n}/{d}, 95% range {lo:.0%}-{hi:.0%})"


def summarize(rows: list, sanity: list) -> dict:
    ans = [r for r in rows if r["kind"] == "answerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]
    c = Counter(r["judge"]["correctness"] for r in ans)
    # A refusal makes no claims, so grounding and citations are measured on real answers only
    claims = [r for r in ans if not r["refused"]]
    g = Counter(r["judge"]["grounded"] for r in claims)
    una_answered = [r for r in una if not r["refused"]]
    with_ev = [r for r in ans if r["evidence_retrieved"]]
    without_ev = [r for r in ans if not r["evidence_retrieved"]]

    def correct_share(subset):
        return pct(sum(r["judge"]["correctness"] == "correct" for r in subset), len(subset))

    def mean_heuristic(subset):
        vals = [r["heuristic_grounding"] for r in subset if r["heuristic_grounding"] is not None]
        return round(statistics.mean(vals), 2) if vals else None

    return {
        "answerable_questions": len(ans),
        "correct": pct(c["correct"], len(ans)),
        "partially_correct": pct(c["partially_correct"], len(ans)),
        "incorrect": pct(c["incorrect"], len(ans)),
        "grounded_yes": pct(g["yes"], len(claims)),
        "grounded_partly": pct(g["partly"], len(claims)),
        "grounded_no": pct(g["no"], len(claims)),
        "false_refusals": pct(sum(r["refused"] for r in ans), len(ans)),
        "answers_with_citations": pct(sum(r["citations"]["has_citation"] for r in claims), len(claims)),
        "answers_with_invalid_citations": pct(sum(bool(r["citations"]["invalid_citations"]) for r in claims), len(claims)),
        "qasper_answer_f1": round(statistics.mean(r["answer_f1"] for r in ans), 3) if ans else None,
        "correct_when_evidence_retrieved": correct_share(with_ev),
        "correct_when_evidence_missed": correct_share(without_ev),
        "heuristic_score_when_grounded_yes": mean_heuristic([r for r in claims if r["judge"]["grounded"] == "yes"]),
        "heuristic_score_when_not_fully_grounded": mean_heuristic([r for r in claims if r["judge"]["grounded"] in ("partly", "no")]),
        "unanswerable_questions": len(una),
        "correct_refusals": pct(sum(r["refused"] for r in una), len(una)),
        "unanswerable_answered_and_grounded": pct(sum(r["judge"]["grounded"] == "yes" for r in una_answered), len(una_answered)),
        "judge_sanity_human_vs_human_correct": pct(sum(s["correctness"] == "correct" for s in sanity), len(sanity)),
        "judge_sanity_human_vs_human_correct_or_partial": pct(
            sum(s["correctness"] in ("correct", "partially_correct") for s in sanity), len(sanity)),
        "median_answer_latency_s": round(statistics.median(r["latency_s"] for r in rows), 2) if rows else None,
    }


def write_report(summary: dict, rows: list, meta: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "questions": rows}, indent=2), encoding="utf-8")
    s = summary
    md = [
        f"# QASPER answer evaluation: `{name}`\n",
        f"- Papers: {meta['papers']} (QASPER {meta['split']} split, seed {meta['seed']}); one answerable question per paper, "
        f"plus every question all annotators marked unanswerable",
        f"- Generator: `{meta['llm_model']}` via the app pipeline (retrieval_mode={meta['retrieval_mode']}, k={meta['retrieval_k']})",
        f"- Judge: `{meta['judge_model']}` (a different model family, to avoid a model grading its own answers)",
        f"- Complete: {meta['complete']}" + ("" if meta["complete"] else " (Groq daily limit reached; re-run to continue)") + "\n",
        "## Answerable questions\n",
        "| Measure | Result |\n|---|---|",
        f"| Correct (judge vs. human reference answers) | {s['correct']} |",
        f"| Partially correct | {s['partially_correct']} |",
        f"| Incorrect | {s['incorrect']} |",
        f"| Fully grounded in the retrieved passages (answers that were not refusals) | {s['grounded_yes']} |",
        f"| Partly grounded | {s['grounded_partly']} |",
        f"| Not grounded | {s['grounded_no']} |",
        f"| Refused although answerable | {s['false_refusals']} |",
        f"| Answers with at least one [S#] citation (not refusals) | {s['answers_with_citations']} |",
        f"| Answers citing a source that does not exist | {s['answers_with_invalid_citations']} |",
        f"| QASPER Answer-F1 (standard token overlap) | {s['qasper_answer_f1']} |\n",
        "## Where errors come from\n",
        "| | Correct |\n|---|---|",
        f"| Evidence was in the retrieved passages | {s['correct_when_evidence_retrieved']} |",
        f"| Evidence was not retrieved | {s['correct_when_evidence_missed']} |\n",
        "## Unanswerable questions\n",
        f"Refused: {s['correct_refusals']}. Answered instead, and fully grounded in the retrieved passages: "
        f"{s['unanswerable_answered_and_grounded']}. QASPER marks a question unanswerable when the paper does not state "
        f"the answer explicitly, so a grounded inference (e.g. 'only English datasets are used') is not necessarily a "
        f"hallucination. With so few questions this is indicative only.\n",
        "## Is the old grounding heuristic useful?\n",
        f"Average keyword-overlap score when the judge found the answer fully grounded: "
        f"{s['heuristic_score_when_grounded_yes']}; when partly or not grounded: {s['heuristic_score_when_not_fully_grounded']}.\n",
        "## Judge sanity check\n",
        f"The judge graded one human annotator's answer against another's ({meta['sanity_checks']} questions). "
        f"Correct: {s['judge_sanity_human_vs_human_correct']}; correct or partial: "
        f"{s['judge_sanity_human_vs_human_correct_or_partial']}. QASPER annotators often disagree, so this is a rough "
        f"ceiling for the system's correctness, and a check that the judge does not mark good answers wrong.\n",
        "## Incorrect or not-grounded answers\n",
    ]
    for r in rows:
        j = r.get("judge") or {}
        if r["kind"] == "answerable" and (j.get("correctness") == "incorrect" or j.get("grounded") == "no"):
            md.append(f"- **{r['question']}** ({r['paper_id']}): correctness={j.get('correctness')}, "
                      f"grounded={j.get('grounded')}, evidence retrieved={r['evidence_retrieved']}  \n"
                      f"  reference: _{r['references'][0][:150]}_  \n  judge: {j.get('reason', '')[:250]}\n")
    path = RESULTS_DIR / f"{name}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--name", default=None, help="report name in eval/results/ (default answers_<split>)")
    ap.add_argument("--max-questions", type=int, default=None, help="only the first N questions (smoke test)")
    args = ap.parse_args()
    name = args.name or f"answers_{args.split}"

    from app.core.config import settings
    from app.services.rag_engine import rag_engine_service
    from langchain_groq import ChatGroq

    from app.services.rag_engine import normalize_citations

    if not settings.GROQ_API_KEY:
        sys.exit("GROQ_API_KEY is not set.")
    # Same model and settings as the app, but more patient with 429s (8K tokens/min on the free tier)
    rag_engine_service._llm = ChatGroq(model=settings.LLM_MODEL, temperature=settings.LLM_TEMPERATURE,
                                       api_key=settings.GROQ_API_KEY, max_retries=6, request_timeout=120)
    judge_llm = _judge_llm()

    index_key = f"{settings.PRIMARY_EMBED_MODEL.replace('/', '_')}_cs{settings.CHUNK_SIZE}_ov{settings.CHUNK_OVERLAP}"
    answer_key = f"{index_key}_{settings.RETRIEVAL_MODE}_{settings.LLM_MODEL.replace('/', '_')}"
    sample = load_sample(args.split, args.papers, args.seed)
    questions = [q for q in select_questions(sample, args.seed)
                 if (DATA_DIR / "parsed" / f"{q['paper_id']}.json").exists()]
    questions = questions[:args.max_questions] if args.max_questions else questions
    print(f"{len(questions)} questions ({sum(q['kind'] == 'unanswerable' for q in questions)} unanswerable)", flush=True)

    rows, sanity, complete = [], [], True
    try:
        for i, item in enumerate(questions, start=1):
            print(f"[{i}/{len(questions)}] {item['kind']:12} {item['question'][:80]}", flush=True)
            gen = generate(item, answer_key)
            # Re-apply the app's citation cleanup, so cached answers benefit from later fixes to it
            gen["answer"] = normalize_citations(gen["answer"])
            row = {
                "paper_id": item["paper_id"], "question_id": item["question_id"], "question": item["question"],
                "kind": item["kind"], "references": item["references"], "answer": gen["answer"],
                "refused": is_refusal(gen["answer"]),
                "citations": citation_check(gen["answer"], gen["n_sources"]),
                "heuristic_grounding": gen["heuristic_grounding"], "latency_s": gen["latency_s"],
            }
            if item["kind"] == "answerable":
                row["evidence_retrieved"] = evidence_retrieved(item["annotations"], gen["context"])
                row["answer_f1"] = round(answer_f1(gen["answer"], item["references"]), 3)
                row["judge"] = judge(f"{answer_key}_{item['question_id']}", item["question"],
                                     item["references"], gen["context"], gen["answer"], judge_llm)
            elif not row["refused"]:
                # Annotators found no answer, but the system gave one: is it at least grounded?
                row["judge"] = judge(f"{answer_key}_{item['question_id']}", item["question"],
                                     ["(the annotators marked this question unanswerable)"],
                                     gen["context"], gen["answer"], judge_llm)
            rows.append(row)

        # Judge sanity check: human annotator B graded against annotator A
        candidates = [q for q in questions if q["kind"] == "answerable" and len(q["references"]) >= 2]
        for item in candidates[:SANITY_CHECKS]:
            a, b = item["annotations"][0], item["annotations"][1]
            passages = "\n\n".join(_FLOAT_PREFIX.sub("", e) for e in b["evidence"]) or "(no passages)"
            verdict = judge(f"sanity_{item['question_id']}", item["question"], [reference_text(a)],
                            passages, reference_text(b), judge_llm)
            sanity.append({"question_id": item["question_id"], **verdict})
    except DailyLimitReached as e:
        complete = False
        print(f"\nGroq daily limit reached, stopping. Progress is cached; re-run later to continue.\n  {e}", flush=True)

    summary = summarize(rows, sanity)
    meta = {
        "split": args.split, "seed": args.seed, "papers": len(sample), "complete": complete,
        "llm_model": settings.LLM_MODEL, "judge_model": JUDGE_MODEL, "retrieval_mode": settings.RETRIEVAL_MODE,
        "retrieval_k": settings.RETRIEVAL_K, "sanity_checks": len(sanity),
    }
    report = write_report(summary, rows, meta, name)
    print(json.dumps(summary, indent=2))
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
