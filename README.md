
SPAM DETECTION – MACHINE LEARNING PROJECT

This project builds a spam classifier using NLP and Machine Learning.

FEATURES
- Text preprocessing (cleaning, tokenization)
- TF-IDF Vectorization
- Naive Bayes Classifier
- Precision, Recall, F1-score evaluation
- Model persistence using joblib
- CLI-based prediction

FILES
- spam_detection.py : main project code
- spam.csv          : dataset
- spam_model.pkl    : saved model (generated after run)

RUN
pip install pandas scikit-learn joblib
python spam_detection.py

PREDICT
python spam_detection.py --predict "Win money now"
