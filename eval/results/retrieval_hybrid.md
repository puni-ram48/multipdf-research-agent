# QASPER retrieval evaluation: `retrieval_hybrid`

- Papers: 30 (QASPER test split, seed 42); answerable questions with evidence: 107; skipped (unanswerable / no evidence): 4
- Settings: chunk_size=2000, overlap=400, embedding=BAAI/bge-large-en-v1.5, retrieval_mode=hybrid, k=7 (broad questions: 12)
- PDFs failed to download/parse: none
- Median retrieval latency: 105.3 ms per question

**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. *parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below 100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* (Wilson interval) is where the true rate likely lies given the sample size.

### Overall (107 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 35.5% | 69.2% | 78.5% | 85.0% | 80.3% | 0.533 | 97.8% |

95% range for hit@k: 77% to 91%


### Evidence in text (96 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 34.4% | 69.8% | 79.2% | 84.4% | 79.1% | 0.528 | 97.5% |

95% range for hit@k: 76% to 90%


### Evidence in a table or figure (11 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 45.5% | 63.6% | 72.7% | 90.9% | 90.9% | 0.577 | 100.0% |

95% range for hit@k: 62% to 98%


## Sample of misses (no evidence in any retrieved chunk)

- **How do they think this treebank will support research on second language acquisition?**  
  evidence: _Finally, a corpus that is annotated with both grammatical errors and syntactic dependencies paves the way for empirical investigation of the relation between gr..._  
  retrieved sections: Abstract, 1 Introduction, 9 Conclusion, 5 Annotation Scheme for ESL, 8 RelatedWork

- **What are their baseline models?**  
  evidence: _Our first experiment measures tagging and parsing accuracy on the TLE and approximates the global impact of grammatical errors on automatic annotation via perfo..._  
  retrieved sections: 10 Acknowledgements, 3 Annotator Training, 7 Parsing Experiments, 2 Treebank Overview, 5 Annotation Scheme for ESL

- **who labelled the tweets?**  
  evidence: _We selected two topics for each of the three topic types described in the last section for a total of six topics (see Figure FIGREF2 for list of topics). We col..._  
  retrieved sections: Introduction, Problem Statement, Syntactic Features, Abstract, Tweet Acts: A Speech Act Classifier for Twitter

- **Do the authors offer a hypothesis as to why the system performs better on short descriptions than longer ones?**  
  evidence: _MagiCoder behaves very well on very short descriptions (class 1) and on short ones (class 2). Recall and precision remain greater than 50% up to class 4. Notice..._  
  retrieved sections: 5.1.1. Experiment: analysis of results, 5. Testing MagiCoder performances, 6.3. Connectives in the narrative descriptions, 3.3. MagiCoder complexity analysis, 3.1. MagiCoder: overview, La segnalazione spontanea in Italia, 2.1. Natural language processing and text mining in medicine

- **What is the Ritter dataset?**  
  evidence: _In order to check the overall performance of the proposed technique, we ran our algorithm without any further rule or apriori knowledge using a gold standard fo..._  
  retrieved sections: 4 Experiments, 6 Conclusions, Abstract, 5 Discussion, NER Images Candidates (number of trained models)

- **what are the existing approaches?**  
  evidence: _As can be seen in Table TABREF24 , the work by BIBREF12 , in which character n-grams and gender information were used as features, obtained the quite low F-scor..._  
  retrieved sections: 1 Introduction, 3 Related Work, 6 Conclusions and Future Work, 5.5 Results, 2 Problem Statement, 4.2 Classification

- **What are their baselines?**  
  evidence: _The optimised models are evaluated against two baseline systems: i) an unoptimised linear-kernel SVM (configured with default parameter settings) based on word ..._  
  retrieved sections: 5 Results

- **How long is the training dataset for English?**  
  evidence: _The English and Dutch corpus contain 113,698 and 78,387 posts, respectively. As shown in Table TABREF36 , the experimental corpus features a heavily imbalanced ..._  
  retrieved sections: 4.1 Pre-processing and Feature Engineering, 2.2 Detecting and Preventing Cyberbullying, 5 Results, 3 Data Collection and Annotation, Abstract, 3.6 Annotation Statistics

- **What does it mean for sentences to be "lexically overlapping"?**  
  evidence: _Explanations for a given question here take the form of a list of sentences, where each sentence is a reference to a specific table row in the table store. To i..._  
  retrieved sections: 4.3. Explanation Graphs and Sentence Roles, 5.2. Explanation Overlap, 1. Introduction, 4.2. Tables and Table Rows, 7. Acknowledgements

- **Is there a benchmark to compare the different approaches?**  
  evidence: _Evaluating conversational agents is an open research problem in the field. With the inclusion of emotion component in the modern conversation agents, evaluating..._  
  retrieved sections: 1. Introduction, 4.1. Sequence to Sequence approaches for dialogue modelling, 7. Approaches to Human-ize agents

- **What work pioneered the field of conversational agents?**  
  evidence: _Initially, the interactive dialogue systems were based on and limited to speaker independent recognition of isolated words and phrases or limited continuous spe..._  
  retrieved sections: 9. Conclusion, Abstract, 1. Introduction, 5. Knowledge augmented models, The Rapidly Changing Landscape of Conversational Agents

- **How big is the dataset?**  
  evidence: _The dataset we propose contains 446 sets of parallel text. We show the level of abstraction through the number of novel words in the reference summaries, which ..._  
  retrieved sections: 4.1 Levels of abstraction and compression, 1 Introduction, 2 Related work, 7 Conclusion, 3.2 TOS;DR, 5 Summarization baselines

- **What QA system was used in this work?**  
  evidence: _We implement our question answering system using state-of-the-art open source components. Our pipeline is based on the Rasa natural language understanding (NLU)..._  
  retrieved sections: 3 Question Answering System, 1 Introduction, 2 RelatedWork, Incremental Improvement of a Question Answering System by Re-ranking Answer Candidates using Machine Learning, 8 Conclusion, 5 Re-Ranking Approach

- **What language are the captions in?**  
  evidence: _FLOAT SELECTED: Figure 2: Selected visual features and activation heatmaps. The top row labels the dominant pattern for each feature...._  
  retrieved sections: 3 Figure-Caption Correspondence, Abstract, 4.4 Caption and Figure Classification, 4.5 Textbook Question Answering (TQA) for Multi-Modal Machine Comprehension, 1 Introduction, 4.2 Figure-Caption Correspondence

- **What are special architectures this review focuses on that are related to multimodal fusion?**  
  evidence: _This paper reviews the area of modeling and machine learning across multiple modalities based on deep learning, particularly the combination of vision and natur..._  
  retrieved sections: III. FUSION, V. SUMMARY AND PROSPECTS, Abstract, I. INTRODUCTION, D. Visual Reasoning, IV. APPLICATIONS
