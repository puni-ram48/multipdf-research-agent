# QASPER retrieval evaluation: `retrieval_hybrid_validation`

- Papers: 30 (QASPER validation split, seed 42); answerable questions with evidence: 89; skipped (unanswerable / no evidence): 6
- Settings: chunk_size=2000, overlap=400, embedding=BAAI/bge-large-en-v1.5, retrieval_mode=hybrid, k=7 (broad questions: 12)
- PDFs failed to download/parse: none
- Median retrieval latency: 107.2 ms per question

**How to read this.** *hit@n*: the top n chunks contain at least one evidence paragraph the annotators marked. *hit@k (sent to LLM)*: same, for all chunks the app actually sends to the LLM. *recall@k*: share of the evidence paragraphs found in those chunks. *MRR*: 1 / rank of the first chunk with evidence. *parse_coverage*: share of evidence paragraphs that exist anywhere in the parsed chunks; anything below 100% is lost during PDF parsing (or by the text matching), before retrieval even runs. The *95% range* (Wilson interval) is where the true rate likely lies given the sample size.

### Overall (89 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 32.6% | 56.2% | 67.4% | 78.7% | 71.1% | 0.474 | 96.0% |

95% range for hit@k: 69% to 86%


### Evidence in text (67 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 31.3% | 55.2% | 68.7% | 80.6% | 75.2% | 0.470 | 96.2% |

95% range for hit@k: 70% to 88%


### Evidence in a table or figure (22 questions)

| hit@1 | hit@3 | hit@5 | hit@k (sent to LLM) | recall@k | mrr | parse_coverage |
|---|---|---|---|---|---|---|
| 36.4% | 59.1% | 63.6% | 72.7% | 58.9% | 0.485 | 95.5% |

95% range for hit@k: 52% to 87%


## Sample of misses (no evidence in any retrieved chunk)

- **Which methods are considered to find examples of biases and unwarranted inferences??**  
  evidence: _It may be difficult to spot patterns by just looking at a collection of images. Another method is to tag all descriptions with part-of-speech information, so th..._  
  retrieved sections: 2.2. Unwarranted inferences, 1. Introduction, 2. Stereotype-driven descriptions, 2.1. Linguistic bias, 5. Conclusion, Abstract

- **Which variant of the recurrent neural network do they use?**  
  evidence: _As a baseline for the RNN models, we apply a uni-directional RNN which predicts the relation after processing the whole sentence. With this model, we achieve an..._  
  retrieved sections: 4 Recurrent Neural Networks (RNN), 7 Conclusion, Abstract, 1 Introduction, 6.3 Combination of CNNs and RNNs, 4.2 Connectionist Bi-directional RNNs

- **What tasks do they experiment with?**  
  evidence: _We evaluate our models on two typical tasks: text classification and text semantic matching. The results show that our models are more expressive due to their l..._  
  retrieved sections: 5 Experiment, 5.5 Discussion and Qualitative Analysis, 4 Application of Dynamic Compositional Neural Networks, 7 Conclusion, 4.2 Text Semantic Matching

- **How do they analyze contextual similaries across datasets?**  
  evidence: _All corpora provide datasets/splits for answer selection, whereas only (WikiQA, SQuAD) and (WikiQA, SelQA) provide datasets for answer extraction and answer tri..._  
  retrieved sections: 1 Introduction, 2 Intrinsic Analysis, Abstract, 6 Conclusion, 3 Answer Retrieval, 4.3 Answer Triggering

- **What are the baselines?**  
  evidence: _Experimental Setup..._  
  retrieved sections: 5 Experimental Setup, 6 Results, 3 The Pitfalls of Cross-Entropy Loss

- **What type of model is KAR?**  
  evidence: _As shown in Figure FIGREF7 , KAR is an end-to-end MRC model consisting of five layers:..._  
  retrieved sections: 5.3 Model Comparison in the Hunger for Data, 5.2 Model Comparison in both Performance and the Robustness to Noise, 6 Analysis, 3.2 Overall Architecture

- **did they compare with other extractive summarization methods?**  
  evidence: _We evaluated our model on the 515 annotated history of present illness notes, which were split in a 70% train set, 15% development set, and a 15% test set. The ..._  
  retrieved sections: 5. Conclusion, 2. Related Work, 4.1. Upper Bound on Summarization, Abstract, 1. Introduction, 3.2. Upper Bound on Summarization

- **what datasets were used?**  
  evidence: _MIMIC-III is a freely available, deidentified database containing electronic health records of patients admitted to an Intensive Care Unit (ICU) at Beth Israel ..._  
  retrieved sections: 5. Conclusion, Abstract, 3.3.3. Running the Model, 4.2. Labeling History of Present Illness Notes, 3.3.1. Annotation

- **How effective is their NCEL approach overall?**  
  evidence: _In experiments, we first verify the efficiency of NCEL via theoretically comparing its time complexity with other collective alternatives. Afterwards, we train ..._  
  retrieved sections: Impact of NCEL Modules, 5.4 Results on TAC2010 andWW, 4 Neural Collective Entity Linking, 5.5 Qualitative Analysis, 5 Experiments, 5.3 Results on GERBIL

- **Which two pairs of ERPs from the literature benefit from joint training?**  
  evidence: _This work is most closely related to the paper from which we get the ERP data: BIBREF0 . In that work, the authors relate the surprisal of a word, i.e. the (neg..._  
  retrieved sections: Abstract, 5 Results, 6 Discussion, 7 Conclusion, 4 Method

- **What datasets are used?**  
  evidence: _This work is most closely related to the paper from which we get the ERP data: BIBREF0 . In that work, the authors relate the surprisal of a word, i.e. the (neg..._  
  retrieved sections: 4 Method, 7 Conclusion, 6 Discussion, 5 Results

- **How do they demonstrate that this type of EEG has discriminative information about the intended articulatory movements responsible for speech?**  
  evidence: _To further investigate the feature representation achieved by our model, we plot T-distributed Stochastic Neighbor Embedding (tSNE) corresponding to INLINEFORM0..._  
  retrieved sections: 1. INTRODUCTION, 4. CONCLUSIONAND FUTURE DIRECTION, 2. PROPOSED FRAMEWORK, ABSTRACT, 3.1. Dataset

- **How was the spatial aspect of the EEG signal computed?**  
  evidence: _In order to decode spatial connections between the electrodes from the channel covariance matrix, we use a CNN BIBREF19 , in particular a four-layered 2D CNN st..._  
  retrieved sections: 2.1. Preprocessing step, 1. INTRODUCTION, 2.2. Joint variability of electrodes, 4. CONCLUSIONAND FUTURE DIRECTION, 3.1. Dataset, 2. PROPOSED FRAMEWORK

- **How much improvement is gained from Adversarial Reward Augmented Maximum Likelihood (ARAML)?**  
  evidence: _FLOAT SELECTED: Table 4: Automatic evaluation on COCO and EMNLP2017 WMT. Each metric is presented with mean and standard deviation...._  
  retrieved sections: 1 Introduction, Abstract, 2 RelatedWork, 3.1 Task Definition andModel Overview, 3.5 Comparison with RAML andMaliGAN

- **What are the datasets used for evaluation?**  
  evidence: _We evaluated our model on three benchmark datasets, namely the CNN/DailyMail news highlights dataset BIBREF24, the New York Times Annotated Corpus (NYT; BIBREF2..._  
  retrieved sections: 5.3 Human Evaluation, 5.1 Automatic Evaluation, 4 Experimental Setup
