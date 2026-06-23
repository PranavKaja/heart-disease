# Heart Disease Prediction

> Six classifiers compared on the 13-feature clinical heart dataset, the strongest served as a Flask app that scores risk from a form.

**Result:** 93% accuracy (Random Forest); a top-3 majority-vote ensemble at 91%.
**Stack:** Python, scikit-learn, Flask, pandas
**Live case study:** https://pranavkaja.vercel.app/projects/heart-disease-prediction

## The problem

Predict heart-disease risk from 13 standard clinical inputs, and make it usable, not just a number in a notebook.

## Approach

- Compared six classifiers on the same split: Logistic Regression, Random Forest, SVM, KNN, Decision Tree, Naive Bayes.
- Combined the three strongest by majority vote.
- Served the champion as a Flask app that scores risk from a 13-field form.

## Results

- Random Forest: 93% accuracy.
- Top-3 ensemble: 91% accuracy.
- Deployed as a working web app, not just a notebook.

## Run it

```bash
git clone https://github.com/PranavKaja/heart-disease.git
cd heart-disease
pip install -r requirements.txt
python app.py   # then open http://localhost:5000
```

## Notes

Public UCI-style heart dataset, 13 clinical features. No private patient data.

---
Part of my [portfolio](https://pranavkaja.vercel.app). Built by Pranav Kaja.
