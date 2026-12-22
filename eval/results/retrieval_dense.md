# QASPER retrieval evaluation: `retrieval_dense`

- Papers: 30 (QASPER test split, seed 42); answerable questions with evidence: 107; skipped (unanswerable / no evidence): 4
- Settings: chunk_size=2000, overlap=400, embedding=BAAI/bge-large-en-v1.5, retrieval_mode=dense, k=7 (broad questions: 12)
- PDFs failed to download/parse: none
- Median retrieval latency: 109.1 ms per question

**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. *parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below 100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* (Wilson interval) is where the true rate likely lies given the sample size.

### Overall (107 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 32.7% | 64.5% | 75.7% | 82.2% | 78.5% | 0.494 | 97.7% |

95% range for hit@k: 74% to 88%


### Evidence in text (96 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 30.2% | 62.5% | 74.0% | 81.2% | 77.1% | 0.473 | 97.5% |

95% range for hit@k: 72% to 88%


### Evidence in a table or figure (11 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 54.5% | 81.8% | 90.9% | 90.9% | 90.9% | 0.685 | 100.0% |

95% range for hit@k: 62% to 98%


## Sample of misses (no evidence in any retrieved chunk)

- **How do they think this treebank will support research on second language acquisition?**  
  evidence: _Finally, a corpus that is annotated with both grammatical errors and syntactic dependencies paves the way for empirical investigation of the relation between gr..._  
  retrieved sections: 1 Introduction, Abstract, 9 Conclusion, 8 RelatedWork, 3 Annotator Training, 5 Annotation Scheme for ESL

- **What are their baseline models?**  
  evidence: _Our first experiment measures tagging and parsing accuracy on the TLE and approximates the global impact of grammatical errors on automatic annotation via perfo..._  
  retrieved sections: 10 Acknowledgements, 3 Annotator Training, 7 Parsing Experiments, 2 Treebank Overview, 5 Annotation Scheme for ESL

- **who labelled the tweets?**  
  evidence: _We selected two topics for each of the three topic types described in the last section for a total of six topics (see Figure FIGREF2 for list of topics). We col..._  
  retrieved sections: Problem Statement, Syntactic Features, Introduction, Conclusions and Future Work, Semantic Features, Tweet Acts: A Speech Act Classifier for Twitter

- **What is the Ritter dataset?**  
  evidence: _In order to check the overall performance of the proposed technique, we ran our algorithm without any further rule or apriori knowledge using a gold standard fo..._  
  retrieved sections: 4 Experiments, 6 Conclusions, Abstract, NER Images Candidates (number of trained models), 5 Discussion

- **what are the existing approaches?**  
  evidence: _As can be seen in Table TABREF24 , the work by BIBREF12 , in which character n-grams and gender information were used as features, obtained the quite low F-scor..._  
  retrieved sections: 6 Conclusions and Future Work, 1 Introduction, 3 Related Work, 5.5 Results, 4.2 Classification, 5.1 Data Preprocessing

- **What are their baselines?**  
  evidence: _The optimised models are evaluated against two baseline systems: i) an unoptimised linear-kernel SVM (configured with default parameter settings) based on word ..._  
  retrieved sections: 3.6 Annotation Statistics, 4.1 Pre-processing and Feature Engineering, 5 Results

- **What does it mean for sentences to be "lexically overlapping"?**  
  evidence: _Explanations for a given question here take the form of a list of sentences, where each sentence is a reference to a specific table row in the table store. To i..._  
  retrieved sections: 5.2. Explanation Overlap, 4.3. Explanation Graphs and Sentence Roles, 7. Acknowledgements, 1. Introduction, WorldTree: A Corpus of Explanation Graphs for Elementary Science Questions supporting Multi-Hop Inference

- **Does the new relative position encoder require more parameters?**  
  evidence: _The edge between input elements $x_i$ and $x_j$ is represented by vectors $a^V_{ij}, a^K_{ij} \in \mathbb {R}^{d_a}$ . The motivation for learning two distinct ..._  
  retrieved sections: 4.2 Machine Translation, 3.2 Relative Position Representations, 2.1 Transformer, 1 Introduction, 5 Conclusions, 3.3 Efficient Implementation

- **Can the new position representation be generalized to other tasks?**  
  evidence: _We also evaluated the impact of ablating each of the two relative position representations defined in section "Conclusions" , $a^V_{ij}$ in eq. ( 6 ) and $a^K_{..._  
  retrieved sections: Self-Attention with Relative Position Representations, 1 Introduction, 3.2 Relative Position Representations, 5 Conclusions, 3.3 Efficient Implementation, 4.2 Machine Translation

- **What work pioneered the field of conversational agents?**  
  evidence: _Initially, the interactive dialogue systems were based on and limited to speaker independent recognition of isolated words and phrases or limited continuous spe..._  
  retrieved sections: 2. Early Techniques, Abstract, 1. Introduction, 9. Conclusion, The Rapidly Changing Landscape of Conversational Agents

- **How big is the dataset?**  
  evidence: _The dataset we propose contains 446 sets of parallel text. We show the level of abstraction through the number of novel words in the reference summaries, which ..._  
  retrieved sections: 4.1 Levels of abstraction and compression, 1 Introduction, 5 Summarization baselines, 2 Related work, 3.2 TOS;DR, 4.2 Readability

- **What QA system was used in this work?**  
  evidence: _We implement our question answering system using state-of-the-art open source components. Our pipeline is based on the Rasa natural language understanding (NLU)..._  
  retrieved sections: 8 Conclusion, 1 Introduction, 6 Re-Ranking Performance Evaluation, 3.1 Corpora, 2 RelatedWork, 3 Question Answering System

- **How big is the test set used for evaluating the proposed re-ranking approach?**  
  evidence: _The performance of the implemented QA system and of our re-ranking approach is assessed using a separate test corpus. It includes 3084 real user requests from a..._  
  retrieved sections: 6 Re-Ranking Performance Evaluation, 5 Re-Ranking Approach, 7 Discussion, 8 Conclusion, begin, 1 Introduction, 2 RelatedWork

- **How are applications presented in Overton?**  
  evidence: _The schema is changed infrequently, and many engineers who use Overton simply select an existing schema. Applications are customized by providing supervision in..._  
  retrieved sections: 2.3 A Day in the Life of an Overton Engineer, 1 Introduction, 2 An Overview of Overton, 2.1 Overton's Schema

- **What language are the captions in?**  
  evidence: _FLOAT SELECTED: Figure 2: Selected visual features and activation heatmaps. The top row labels the dominant pattern for each feature...._  
  retrieved sections: 1 Introduction, 4.5 Textbook Question Answering (TQA) for Multi-Modal Machine Comprehension, 4.3 Image-Sentence Matching, 3 Figure-Caption Correspondence, Abstract, 4.2 Figure-Caption Correspondence
