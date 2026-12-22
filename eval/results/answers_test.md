# QASPER answer evaluation: `answers_test`

- Papers: 30 (QASPER test split, seed 42); one answerable question per paper, plus every question all annotators marked unanswerable
- Generator: `openai/gpt-oss-120b` via the app pipeline (retrieval_mode=hybrid, k=7)
- Judge: `qwen/qwen3.8-27b` (a different model family, to avoid a model grading its own answers)
- Complete: True

## Answerable questions

| Measure | Result |
|---|---|
| Correct (judge vs. human reference answers) | 85.7% (24/28, 95% range 68%-94%) |
| Partially correct | 7.1% (2/28, 95% range 2%-23%) |
| Incorrect | 7.1% (2/28, 95% range 2%-23%) |
| Fully grounded in the retrieved passages (answers that were not refusals) | 92.0% (23/25, 95% range 75%-98%) |
| Partly grounded | 8.0% (2/25, 95% range 2%-25%) |
| Not grounded | 0.0% (0/25, 95% range 0%-13%) |
| Refused although answerable | 10.7% (3/28, 95% range 4%-27%) |
| Answers with at least one [S#] citation (not refusals) | 88.0% (22/25, 95% range 70%-96%) |
| Answers citing a source that does not exist | 0.0% (0/25, 95% range 0%-13%) |
| QASPER Answer-F1 (standard token overlap) | 0.121 |

## Where errors come from

| | Correct |
|---|---|
| Evidence was in the retrieved passages | 87.0% (20/23, 95% range 68%-96%) |
| Evidence was not retrieved | 80.0% (4/5, 95% range 38%-96%) |

## Unanswerable questions

Refused: 25.0% (1/4, 95% range 5%-70%). Answered instead, and fully grounded in the retrieved passages: 66.7% (2/3, 95% range 21%-94%). QASPER marks a question unanswerable when the paper does not state the answer explicitly, so a grounded inference (e.g. 'only English datasets are used') is not necessarily a hallucination. With so few questions this is indicative only.

## Is the old grounding heuristic useful?

Average keyword-overlap score when the judge found the answer fully grounded: 0.76; when partly or not grounded: 0.58.

## Judge sanity check

The judge graded one human annotator's answer against another's (10 questions). Correct: 80.0% (8/10, 95% range 49%-94%); correct or partial: 80.0% (8/10, 95% range 49%-94%). QASPER annotators often disagree, so this is a rough ceiling for the system's correctness, and a check that the judge does not mark good answers wrong.

## Incorrect or not-grounded answers

- **Do they explore how their word representations vary across languages?** (1612.07486): correctness=incorrect, grounded=no, evidence retrieved=True  
  reference: _Yes_  
  judge: The system claims the information is not available, but the passages explicitly state that the authors explore the language vectors and their structure (e.g., Section 5.2 'Structure of the language space' and the Abstract). Therefore, the answer cont

- **What QA system was used in this work?** (1908.10149): correctness=incorrect, grounded=no, evidence retrieved=False  
  reference: _We implement our question answering system using state-of-the-art open source components._  
  judge: The system claims the information is unavailable, but the reference answers and passage S2 explicitly state that the QA system was implemented using state-of-the-art open source components (and the reference mentions Rasa). Therefore, the answer is i
