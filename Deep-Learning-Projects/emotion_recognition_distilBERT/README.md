# Emotion Recognition Using DistilBERT

## 1. Project Overview

This project applies a pretrained Transformer-based neural network to Natural Language Processing (NLP), focusing on emotion recognition in text.

The objective is to develop a text classification model capable of identifying six different emotions expressed in natural language using a fine-tuned DistilBERT model.

## 2. Model and Technologies

- **Model:** DistilBERT (`distilbert-base-uncased`)
- **Architecture:** Transformer Encoder
- **Framework:** PyTorch
- **Libraries:** Hugging Face Transformers, Datasets, Scikit-learn
- **Task:** Multi-class text classification

DistilBERT is a lightweight pretrained Transformer encoder that was fine-tuned for emotion classification using the Hugging Face Trainer API.

## 3. Dataset

The project uses the [Emotion Dataset](https://huggingface.co/datasets/dair-ai/emotion), which contains text samples labeled with six emotion categories:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

The dataset is divided into three subsets:

| Dataset Split | Number of Examples |
|---|---:|
| Training | 16,000 |
| Validation | 2,000 |
| Testing | 2,000 |

## 4. Methodology

The project follows these main steps:

1. Load and explore the Emotion dataset.
2. Tokenize text using the DistilBERT tokenizer.
3. Load the pretrained DistilBERT sequence classification model.
4. Fine-tune the model on the training dataset.
5. Evaluate model performance on the test dataset.
6. Test predictions on new text examples.

The model was fine-tuned for three epochs using the Hugging Face Trainer API. The best-performing model was selected based on validation macro F1-score.

## 5. Results and Evaluation

The fine-tuned model achieved the following performance on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 92.25% |
| Macro F1-score | 87.78% |

### Per-Class Performance

| Emotion | F1-score |
|---|---:|
| Sadness | 0.959 |
| Joy | 0.947 |
| Anger | 0.911 |
| Fear | 0.886 |
| Love | 0.825 |
| Surprise | 0.738 |

The model achieved its strongest results when recognizing sadness and joy. Surprise was the most challenging category, partly due to its smaller representation in the dataset.

The confusion matrix and classification report are included in the notebook for a more detailed evaluation.

## 6. Example Predictions

The trained model was tested on several new text inputs:

| Example Text | Predicted Emotion |
|---|---|
| "I am so happy that I finally passed my exam." | Joy |
| "I feel completely hopeless and alone tonight." | Sadness |
| "It makes me furious." | Anger |
| "I am terrified of walking home alone." | Fear |
| "I adore my family." | Love |

### Challenging Examples

Additional experiments also revealed some limitations:

- Sarcastic sentences can be incorrectly classified as positive.
- Very short sentences, such as "fine", may not provide enough context for reliable classification.
- Sentences expressing multiple emotions can be difficult to classify into a single category.

These examples demonstrate that high overall accuracy does not guarantee correct predictions for every individual sentence.

## 7. Repository Contents

- `emotion_recognition.ipynb` — Complete implementation, dataset exploration, model fine-tuning, evaluation, and example predictions.
- `README.md` — Project description, methodology, results, and documentation.
- `requirements.txt` — Python dependencies required to run the project.

## 8. How to Run

### Install Dependencies

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/mavzunaa/Deep-Learning-Portfolio.git
cd Emotion-Recognition
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

### Run the Notebook

Open `emotion_recognition.ipynb` in Jupyter Notebook or Google Colab and execute the cells in order.

A GPU is recommended for faster model training, although CPU execution is also possible.

## 9. Conclusion

This project demonstrates how a pretrained Transformer encoder can be fine-tuned for multi-class emotion recognition.

The model achieved 92.25% test accuracy and an 87.78% macro F1-score, showing strong overall classification performance.

However, the results also highlight challenges involving less frequent emotion categories, ambiguous language, sarcasm, and sentences expressing multiple emotions.

Overall, the experiment demonstrates the effectiveness of Transformer-based encoder models for natural language classification tasks.
