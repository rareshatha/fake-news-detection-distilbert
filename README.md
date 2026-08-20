# Fake News Detection with Fine-Tuned DistilBERT

## Overview

This project presents a Natural Language Processing (NLP) approach for detecting fake news using a fine-tuned DistilBERT transformer model.

The project compares the performance of a transformer-based model against a traditional machine learning baseline using TF-IDF features and a Multinomial Naive Bayes classifier.

The main goal is to investigate whether contextual language representations from transformer models can improve fake news classification compared with conventional text classification techniques.

## Project Objectives

- Develop an automated system for classifying news articles as real or fake.
- Fine-tune a pre-trained DistilBERT model for binary text classification.
- Develop a TF-IDF + Naive Bayes baseline.
- Compare both approaches using standard classification metrics.
- Analyze the strengths and limitations of transformer-based and traditional NLP approaches.

## Dataset

The project uses the FakeNewsNet dataset, containing thousands of labeled news articles.

The textual data was preprocessed and divided into training, validation, and test sets.

For DistilBERT, long articles were truncated to the model's maximum sequence length of 512 tokens.

## Methodology

### 1. DistilBERT

A pre-trained DistilBERT model was fine-tuned for binary classification.

The model receives the text of a news article and predicts one of two classes:

- Real News
- Fake News

DistilBERT was selected because it provides a strong balance between language understanding, computational efficiency, and model size.

The model was fine-tuned using:

- Pre-trained DistilBERT
- Transformer-based text representations
- Adam optimizer
- Learning rate: 2e-5
- 3 training epochs
- GPU acceleration
- Validation-based monitoring

### 2. TF-IDF + Naive Bayes

A traditional machine learning pipeline was implemented as a baseline.

The process included:

1. Text normalization
2. Lowercasing
3. Punctuation removal
4. Stop-word handling
5. TF-IDF feature extraction
6. Multinomial Naive Bayes classification

Both unigram and bigram features were explored.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- TF-IDF
- DistilBERT
- Multinomial Naive Bayes
- Natural Language Processing
- Deep Learning
- Machine Learning

## Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Matthews Correlation Coefficient (MCC)
- Confusion Matrix

## Results

The fine-tuned DistilBERT model significantly outperformed the traditional TF-IDF + Naive Bayes baseline.

| Model | Accuracy | Precision | Recall | F1-Score | MCC |
|---|---:|---:|---:|---:|---:|
| DistilBERT | 100% | 0.92 | 0.94 | 0.93 | 0.86 |
| TF-IDF + Naive Bayes | 93% | 0.85 | 0.75 | 0.80 | 0.60 |

The results demonstrate the advantage of transformer-based contextual representations for identifying subtle linguistic patterns associated with misleading content.

## Key Findings

- DistilBERT achieved stronger overall classification performance.
- Transformer-based representations were better at capturing contextual relationships in text.
- Naive Bayes relied more heavily on individual keywords and n-gram patterns.
- Traditional TF-IDF approaches can struggle with context, sarcasm, and subtle misleading language.
- DistilBERT provided a more robust approach for nuanced text classification.

## Ethical Considerations

Automated fake news detection systems can produce false positives and incorrectly classify legitimate content.

Potential challenges include:

- Bias in training data
- Dataset leakage
- Misclassification of satire
- False positives
- Explainability
- Potential impact on freedom of expression

For real-world deployment, automated predictions should ideally support rather than completely replace human fact-checking.

## Future Improvements

Possible future improvements include:

- Testing additional transformer architectures such as BERT and RoBERTa.
- Expanding the system to multilingual fake news detection.
- Adding explainability techniques.
- Improving detection of satire and sarcasm.
- Using multimodal information such as images and text.
- Implementing human-in-the-loop verification.

## Team

- Roaa Al-Mdani
- Lama Al-Alawfi
- Shatha Mahrous

## License

This project was developed for academic and educational purposes.
