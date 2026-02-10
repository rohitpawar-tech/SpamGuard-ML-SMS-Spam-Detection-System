

#  FINAL PROJECT STRUCTURE (Professional)

```
SpamGuard-ML/
│
├── app.py                     # Main Flask backend
├── spam.csv                   # Dataset
├── model.pkl                  # Trained ML model (auto generated)
├── vectorizer.pkl             # TF-IDF vectorizer (auto generated)
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
│
├── templates/
│   └── index.html             # Frontend HTML
│
├── static/
│   ├── style.css              # CSS styling
│   └── script.js              # Optional JS (if using AJAX)
│
└── screenshots/
    └── demo.png               # UI screenshot (for GitHub preview)
```

---

#  requirements.txt

Create this file:

```
flask
pandas
scikit-learn
numpy
```

---

#  README.md (Professional Version – Copy Paste)

```
# SpamGuard ML – Intelligent SMS Spam Detection System

## Overview
SpamGuard ML is a Machine Learning-based web application that detects whether an SMS message is Spam or Not Spam.  
The system uses Natural Language Processing (NLP) and a supervised classification model deployed using Flask.

## Features
- Real-time SMS spam detection
- Confidence score prediction
- Suspicious keyword extraction
- REST API endpoint (/api/predict)
- Clean and responsive UI

## Tech Stack
- Python
- Flask
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes

## Machine Learning Workflow
1. Data Cleaning & Preprocessing
2. Label Encoding (Spam = 1, Ham = 0)
3. TF-IDF Feature Extraction
4. Train-Test Split
5. Model Training using MultinomialNB
6. Model Evaluation (~97–98% Accuracy)
7. Deployment using Flask

## API Usage

POST /api/predict

Request:
{
  "message": "Congratulations! You won a free gift."
}

Response:
{
  "is_spam": true,
  "confidence": 98.3,
  "keywords": ["free", "won", "gift"]
}

## Installation

1. Clone the repository:
   git clone https://github.com/yourusername/SpamGuard-ML.git

2. Navigate to project folder:
   cd SpamGuard-ML

3. Install dependencies:
   pip install -r requirements.txt

4. Run the application:
   python app.py

5. Open in browser:
   http://127.0.0.1:5000

## Author
Rohit Pawar  
Machine Learning Internship – Level 5
```

---

# 

Machine Learning-based SMS Spam Detection System using TF-IDF and Naive Bayes with Flask web deployment and REST API support.

---


