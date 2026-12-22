# QASPER retrieval evaluation: `retrieval_dense_validation`

- Papers: 30 (QASPER validation split, seed 42); answerable questions with evidence: 89; skipped (unanswerable / no evidence): 6
- Settings: chunk_size=2000, overlap=400, embedding=BAAI/bge-large-en-v1.5, retrieval_mode=dense, k=7 (broad questions: 12)
- PDFs failed to download/parse: none
- Median retrieval latency: 101.7 ms per question

**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. *parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below 100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* (Wilson interval) is where the true rate likely lies given the sample size.

### Overall (89 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 32.6% | 56.2% | 68.5% | 73.0% | 63.9% | 0.467 | 95.2% |

95% range for hit@k: 63% to 81%


### Evidence in text (67 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 32.8% | 56.7% | 67.2% | 71.6% | 65.3% | 0.466 | 95.2% |

95% range for hit@k: 60% to 81%


### Evidence in a table or figure (22 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 31.8% | 54.5% | 72.7% | 77.3% | 59.8% | 0.468 | 95.5% |

95% range for hit@k: 57% to 90%


## Sample of misses (no evidence in any retrieved chunk)

- **Is it valid to presume a bad medical wikipedia article should not contain much domain-specific jargon?**  
  evidence: _The idea of considering infoboxes is not novel: for example, in BIBREF7 the authors noticed that the presence of an infobox is a characteristic featured by good..._  
  retrieved sections: Abstract, A matter of words: NLP for quality evaluation of Wikipedia medical articles, 8 Conclusions, 1 Introduction, 7 Related work

- **Which methods are considered to find examples of biases and unwarranted inferences??**  
  evidence: _It may be difficult to spot patterns by just looking at a collection of images. Another method is to tag all descriptions with part-of-speech information, so th..._  
  retrieved sections: 2.2. Unwarranted inferences, 2.1. Linguistic bias, 2. Stereotype-driven descriptions, 1. Introduction, 4. Discussion

- **Which variant of the recurrent neural network do they use?**  
  evidence: _As a baseline for the RNN models, we apply a uni-directional RNN which predicts the relation after processing the whole sentence. With this model, we achieve an..._  
  retrieved sections: 4 Recurrent Neural Networks (RNN), 6.2 Performance of RNNs, 6.4 Comparison with State of the Art, 4.1 Input of the RNNs, 7 Conclusion, 6.3 Combination of CNNs and RNNs

- **which datasets did they experiment with?**  
  evidence: _We carried out our experiments on the Universal Dependencies v1.2 treebanks BIBREF21 , hereafter UD1.2, from which morphosyntactically annotated corpora can be ..._  
  retrieved sections: Contents, 2 MElt, Utilisation d'informations lexicales externes pour l'annotation multilingue en parties du discours, 4.1 Baseline models, 4.2 Models enriched with external lexical information, 5 Conclusion

- **What is the state of the art described in the paper?**  
  evidence: _In this section we discuss the state of the art on conversational systems in three perspectives: types of interactions, types of architecture, and types of cont..._  
  retrieved sections: (iii) Coordinated Aware Chatbots in a Multiparty Conversation, 4.1.1 Topic Classifier, Rule-oriented, 2 Challenges on Chattering, 6 Conclusions and Future Work, A Hybrid Architecture for Multi-Party Conversational Systems

- **What tasks do they experiment with?**  
  evidence: _We evaluate our models on two typical tasks: text classification and text semantic matching. The results show that our models are more expressive due to their l..._  
  retrieved sections: 5 Experiment, 5.5 Discussion and Qualitative Analysis, 6 RelatedWork, 1 Introduction, 4 Application of Dynamic Compositional Neural Networks

- **How do they analyze contextual similaries across datasets?**  
  evidence: _All corpora provide datasets/splits for answer selection, whereas only (WikiQA, SQuAD) and (WikiQA, SelQA) provide datasets for answer extraction and answer tri..._  
  retrieved sections: 1 Introduction, 6 Conclusion, 2 Intrinsic Analysis, 3 Answer Retrieval, Abstract, Analysis of Wikipedia-based Corpora for Question Answering

- **Do they use other evaluation metrics besides ROUGE?**  
  evidence: _We report results on the CNN and DailyMail news highlights datasets BIBREF14 which have been recently used as testbeds for the evaluation of neural summarizatio..._  
  retrieved sections: 5 Experimental Setup, 6 Results, 3 The Pitfalls of Cross-Entropy Loss, 4 Sentence Ranking with Reinforcement Learning

- **How do they define similar equations?**  
  evidence: _In addition to words, EqEmb models can capture the semantic similarity between equations in the collection. We performed qualitative analysis of the model perfo..._  
  retrieved sections: 4.4. Word Representation of Equations, A. Equation Similarity Results Obtained Using CBOW, PV-DM, GloVe and EqEmb

- **Do they report results only on English datasets?**  
  evidence: _A promising strategy to bridge the gap mentioned above is to integrate the neural networks of MRC models with the general knowledge of human beings. To this end..._  
  retrieved sections: 5.1 Experimental Settings, 1 Introduction, 5.2 Model Comparison in both Performance and the Robustness to Noise, 5.3 Model Comparison in the Hunger for Data, Explicit Utilization of General Knowledge in Machine Reading Comprehension

- **What type of model is KAR?**  
  evidence: _As shown in Figure FIGREF7 , KAR is an end-to-end MRC model consisting of five layers:..._  
  retrieved sections: 6 Analysis, 5.3 Model Comparison in the Hunger for Data, 5.2 Model Comparison in both Performance and the Robustness to Noise, 3.2 Overall Architecture

- **did they compare with other extractive summarization methods?**  
  evidence: _We evaluated our model on the 515 annotated history of present illness notes, which were split in a 70% train set, 15% development set, and a 15% test set. The ..._  
  retrieved sections: 2. Related Work, 4.1. Upper Bound on Summarization, 5. Conclusion, 3.2. Upper Bound on Summarization, 1. Introduction, Abstract

- **what datasets were used?**  
  evidence: _MIMIC-III is a freely available, deidentified database containing electronic health records of patients admitted to an Intensive Care Unit (ICU) at Beth Israel ..._  
  retrieved sections: 3.3.3. Running the Model, 5. Conclusion, 4.2. Labeling History of Present Illness Notes, 3.3.1. Annotation

- **How effective is their NCEL approach overall?**  
  evidence: _In experiments, we first verify the efficiency of NCEL via theoretically comparing its time complexity with other collective alternatives. Afterwards, we train ..._  
  retrieved sections: 5.3 Results on GERBIL, 5.4 Results on TAC2010 andWW, 5.1 Baselines and Datasets, Impact of NCEL Modules, 5.5 Qualitative Analysis, 5 Experiments

- **Which two pairs of ERPs from the literature benefit from joint training?**  
  evidence: _This work is most closely related to the paper from which we get the ERP data: BIBREF0 . In that work, the authors relate the surprisal of a word, i.e. the (neg..._  
  retrieved sections: Abstract, 5 Results, 6 Discussion, 7 Conclusion
