# QASPER retrieval evaluation: `retrieval_bm25_validation`

- Papers: 30 (QASPER validation split, seed 42); answerable questions with evidence: 89; skipped (unanswerable / no evidence): 6
- Settings: chunk_size=2000, overlap=400, embedding=BAAI/bge-large-en-v1.5, retrieval_mode=bm25, k=7 (broad questions: 12)
- PDFs failed to download/parse: none
- Median retrieval latency: 0.1 ms per question

**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. *parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below 100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* (Wilson interval) is where the true rate likely lies given the sample size.

### Overall (89 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 23.6% | 49.4% | 60.7% | 73.0% | 61.4% | 0.389 | 96.0% |

95% range for hit@k: 63% to 81%


### Evidence in text (67 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 19.4% | 47.8% | 62.7% | 76.1% | 69.0% | 0.368 | 96.2% |

95% range for hit@k: 65% to 85%


### Evidence in a table or figure (22 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 36.4% | 54.5% | 54.5% | 63.6% | 38.0% | 0.455 | 95.5% |

95% range for hit@k: 43% to 80%


## Sample of misses (no evidence in any retrieved chunk)

- **What biases are found in the dataset?**  
  evidence: _Ethnicity/race..._  
  retrieved sections: Abstract, 3. Detecting stereotype-driven descriptions, 5. Conclusion, 1. Introduction, 4. Discussion

- **Which variant of the recurrent neural network do they use?**  
  evidence: _As a baseline for the RNN models, we apply a uni-directional RNN which predicts the relation after processing the whole sentence. With this model, we achieve an..._  
  retrieved sections: 7 Conclusion, Abstract, 4 Recurrent Neural Networks (RNN), Combining Recurrent and Convolutional Neural Networks for Relation Classification, 1 Introduction, 3 Convolutional Neural Networks (CNN)

- **Did they only experiment with one language pair?**  
  evidence: _We built a phrase-based Chinese-to-English SMT system by using Moses BIBREF18 . Our parallel training text is a collection of parallel corpora from LDC, which w..._  
  retrieved sections: Abstract, Data Set and Toolkits, Capturing Word Pair Ordering in Phrase-Based Beam Search, Our Approach, Conclusion, Dependency Swap Features, +DDP+Path+DS (ours)

- **What news article sources are used?**  
  evidence: _We evaluate the proposed approach on a news corpus consisting of 351,982 articles crawled from the news external references in Wikipedia from 73,734 entity page..._  
  retrieved sections: ABSTRACT, 1. INTRODUCTION, 4.1.2 Authority-based features, Automated News Suggestions for Populating Wikipedia Entity Pages, 2. RELATEDWORK

- **What is the state of the art described in the paper?**  
  evidence: _In this section we discuss the state of the art on conversational systems in three perspectives: types of interactions, types of architecture, and types of cont..._  
  retrieved sections: Rule-oriented, 5.2 CognIA: A Cognitive Investment Advisor, (iii) Coordinated Aware Chatbots in a Multiparty Conversation, 1 Introduction, Abstract, Dyadic Chatbot, 5.2.8 Action Execution

- **What tasks do they experiment with?**  
  evidence: _We evaluate our models on two typical tasks: text classification and text semantic matching. The results show that our models are more expressive due to their l..._  
  retrieved sections: 5 Experiment, 7 Conclusion, 4 Application of Dynamic Compositional Neural Networks, 4.2 Text Semantic Matching, 5.5 Discussion and Qualitative Analysis, Abstract

- **What are the baselines?**  
  evidence: _Experimental Setup..._  
  retrieved sections: 6 Results, 5 Experimental Setup

- **What word embeddings do they test?**  
  evidence: _We present a comparison of the proposed models to existing word embeddings approaches. These are: the Bernoulli embeddings (b-emb) BIBREF1 , continuous bag-of-w..._  
  retrieved sections: 4.4. Word Representation of Equations, 3. Equation Embeddings Models

- **What type of model is KAR?**  
  evidence: _As shown in Figure FIGREF7 , KAR is an end-to-end MRC model consisting of five layers:..._  
  retrieved sections: 2.1 Semantic Relation Chain, 5.2 Model Comparison in both Performance and the Robustness to Noise, 5.3 Model Comparison in the Hunger for Data, Abstract, 1 Introduction, 7 Conclusion

- **what datasets were used?**  
  evidence: _MIMIC-III is a freely available, deidentified database containing electronic health records of patients admitted to an Intensive Care Unit (ICU) at Beth Israel ..._  
  retrieved sections: 5. Conclusion, Abstract

- **Which two pairs of ERPs from the literature benefit from joint training?**  
  evidence: _This work is most closely related to the paper from which we get the ERP data: BIBREF0 . In that work, the authors relate the surprisal of a word, i.e. the (neg..._  
  retrieved sections: Abstract, 6 Discussion, 5 Results, 4 Method, A Appendix

- **What datasets are used?**  
  evidence: _This work is most closely related to the paper from which we get the ERP data: BIBREF0 . In that work, the authors relate the surprisal of a word, i.e. the (neg..._  
  retrieved sections: 4 Method, 7 Conclusion, 6 Discussion, 5 Results

- **How many subjects does the EEG data come from?**  
  evidence: _We evaluate our model on a publicly available dataset, KARA ONE BIBREF17 , composed of multimodal data for stimulus-based, imagined and articulated speech state..._  
  retrieved sections: 3.3. Performance analysis and discussion, 4. CONCLUSIONAND FUTURE DIRECTION, ABSTRACT, 3.2. Training and hyperparameter selection, 1. INTRODUCTION, 2.2. Joint variability of electrodes

- **How much improvement is gained from Adversarial Reward Augmented Maximum Likelihood (ARAML)?**  
  evidence: _FLOAT SELECTED: Table 4: Automatic evaluation on COCO and EMNLP2017 WMT. Each metric is presented with mean and standard deviation...._  
  retrieved sections: Abstract, 1 Introduction, 2 RelatedWork, 3.1 Task Definition andModel Overview, 4.2 Baselines

- **What rouge score do they achieve?**  
  evidence: _We evaluated summarization quality automatically using ROUGE BIBREF32. We report unigram and bigram overlap (ROUGE-1 and ROUGE-2) as a means of assessing inform..._  
  retrieved sections: 2.2 Extractive Summarization, 4.2 Implementation Details, 6 Conclusions, 1 Introduction, 5.1 Automatic Evaluation, Abstract, 5.3 Human Evaluation
