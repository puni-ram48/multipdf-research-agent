# QASPER retrieval evaluation: `retrieval_bm25`

- Papers: 30 (QASPER test split, seed 42); answerable questions with evidence: 107; skipped (unanswerable / no evidence): 4
- Settings: chunk_size=2000, overlap=400, embedding=BAAI/bge-large-en-v1.5, retrieval_mode=bm25, k=7 (broad questions: 12)
- PDFs failed to download/parse: none
- Median retrieval latency: 0.2 ms per question

**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. *parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below 100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* (Wilson interval) is where the true rate likely lies given the sample size.

### Overall (107 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 25.2% | 57.0% | 68.2% | 77.6% | 71.8% | 0.429 | 97.5% |

95% range for hit@k: 69% to 84%


### Evidence in text (96 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 25.0% | 56.2% | 68.8% | 79.2% | 72.8% | 0.428 | 97.3% |

95% range for hit@k: 70% to 86%


### Evidence in a table or figure (11 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 27.3% | 63.6% | 63.6% | 63.6% | 63.6% | 0.439 | 100.0% |

95% range for hit@k: 35% to 85%


## Sample of misses (no evidence in any retrieved chunk)

- **How do they think this treebank will support research on second language acquisition?**  
  evidence: _Finally, a corpus that is annotated with both grammatical errors and syntactic dependencies paves the way for empirical investigation of the relation between gr..._  
  retrieved sections: Abstract, 9 Conclusion, 1 Introduction, 5 Annotation Scheme for ESL, 8 RelatedWork, 2 Treebank Overview

- **What are their baseline models?**  
  evidence: _Our first experiment measures tagging and parsing accuracy on the TLE and approximates the global impact of grammatical errors on automatic annotation via perfo..._  
  retrieved sections: 10 Acknowledgements, 3 Annotator Training, 7 Parsing Experiments, 2 Treebank Overview, 5 Annotation Scheme for ESL

- **How long is the dataset?**  
  evidence: _The TLE currently contains 5,124 sentences (97,681 tokens) with POS tag and dependency annotations in the English Universal Dependencies (UD) formalism BIBREF2 ..._  
  retrieved sections: 8 RelatedWork, 1 Introduction, Abstract, 6 Editing Agreement, 3 Annotator Training

- **What syntactic and semantic features are proposed?**  
  evidence: _Semantic Features..._  
  retrieved sections: Supervised Speech Act Classifier, Features, Conclusions and Future Work, Abstract, Problem Statement

- **Do the authors offer a hypothesis as to why the system performs better on short descriptions than longer ones?**  
  evidence: _MagiCoder behaves very well on very short descriptions (class 1) and on short ones (class 2). Recall and precision remain greater than 50% up to class 4. Notice..._  
  retrieved sections: 2.1. Natural language processing and text mining in medicine, 5. Testing MagiCoder performances, 3.3. MagiCoder complexity analysis, 5.1. Experiment about MagiCoder performances, 5.1.1. Experiment: analysis of results, Abstract, 6.3. Connectives in the narrative descriptions

- **What are the steps in the MagiCoder algorithm?**  
  evidence: _MagiCoder: overview..._  
  retrieved sections: 3.3. MagiCoder complexity analysis, 5.1. Experiment about MagiCoder performances, La segnalazione spontanea in Italia, 3. MagiCoder: an NLP software for ADR automatic encoding

- **How long is their dataset?**  
  evidence: _We begin with a hate speech lexicon containing words and phrases identified by internet users as hate speech, compiled by Hatebase.org. Using the Twitter API we..._  
  retrieved sections: Model

- **What were the performance results of their network?**  
  evidence: _FLOAT SELECTED: Table 5: Our best models on Ja-En...._  
  retrieved sections: Abstract, 2 Unfolding K Networks into a Single Large Neural Network, 4 Results

- **what results did their system obtain?**  
  evidence: _We now present the most interesting results from our experiments. For the evaluation we used standard metrics for classification accuracy, suitable for studying..._  
  retrieved sections: 4 Description of our Recurrent Neural Network-based Approach, 5.2 Deep learning model, 3 Related Work, 1 Introduction, 5.5 Results

- **what are the existing approaches?**  
  evidence: _As can be seen in Table TABREF24 , the work by BIBREF12 , in which character n-grams and gender information were used as features, obtained the quite low F-scor..._  
  retrieved sections: 1 Introduction, 2 Problem Statement, 3 Related Work, 5.5 Results, Abstract

- **What are their baselines?**  
  evidence: _The optimised models are evaluated against two baseline systems: i) an unoptimised linear-kernel SVM (configured with default parameter settings) based on word ..._  
  retrieved sections: 5 Results, Abstract

- **What does it mean for sentences to be "lexically overlapping"?**  
  evidence: _Explanations for a given question here take the form of a list of sentences, where each sentence is a reference to a specific table row in the table store. To i..._  
  retrieved sections: 4.3. Explanation Graphs and Sentence Roles, 1. Introduction, Abstract, 5.2. Explanation Overlap, 4.2. Tables and Table Rows, 3.1. Explanation Depth

- **How is the training time compared to the original position encoding?**  
  evidence: _For our machine translation experiments, the result was a modest 7% decrease in steps per second, but we were able to maintain the same model and batch sizes on..._  
  retrieved sections: 4.2 Machine Translation, 1 Introduction, 2.1 Transformer, 4.1 Experimental Setup, 3.2 Relative Position Representations

- **Is there a benchmark to compare the different approaches?**  
  evidence: _Evaluating conversational agents is an open research problem in the field. With the inclusion of emotion component in the modern conversation agents, evaluating..._  
  retrieved sections: Abstract, 7. Approaches to Human-ize agents, 1. Introduction, 2. Early Techniques, 5. Knowledge augmented models, 4.1. Sequence to Sequence approaches for dialogue modelling

- **What was the proposed use of conversational agents in pioneering work?**  
  evidence: _Early Techniques..._  
  retrieved sections: Abstract, 1. Introduction, 7. Approaches to Human-ize agents, 9. Conclusion
