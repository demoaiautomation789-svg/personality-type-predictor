# 🧠 Personality Type Predictor (Introvert / Extrovert / Ambivert)

A machine learning web app that predicts a person's personality type — **Introvert**, **Extrovert**, or **Ambivert** — based on 29 behavioral and psychological traits. Built end-to-end: from data exploration to a deployed, interactive web app.

**🔗 Live Demo:** [[[[https://personality-type-predictor-built-by-shahzain.streamlit.app]](https://personality-type-predictor-built-by-shahzain.streamlit.app/)]]

---

## 📌 Overview

This project uses a **Support Vector Machine (SVM)** classifier trained on a synthetic dataset of 20,000 samples to predict personality type from traits like social energy, talkativeness, risk-taking, and 26 others. The web app lets anyone answer a few simple questions about themselves and instantly see their predicted personality type with a confidence score.

## ✨ Features

- **99%+ accuracy** SVM model with RBF kernel
- Clean, human-friendly UI — no confusing 0-10 number ratings, just natural language choices (e.g. "Very talkative", "Balanced", "Quiet")
- Traits organized into collapsible sections for easy navigation on both desktop and mobile
- Real-time prediction with a confidence breakdown chart
- Fully responsive Streamlit interface

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Model training | Scikit-learn (SVM), Google Colab |
| Data processing | Pandas, NumPy |
| Feature importance | Permutation Importance |
| Web app | Streamlit |
| Visualization | Plotly |
| Deployment | Streamlit Community Cloud |

## 📊 Dataset

Synthetic dataset with 20,000 rows and 29 numerical behavioral traits (scaled 0–10), balanced across three personality classes (~33% each). See [dataset details](notebooks/) for the full feature list.

## 🧪 Model Performance

| Metric | Score |
|---|---|
| Accuracy | ~99.8% |
| F1-Score (weighted) | ~99.8% |
| Cross-Validation Accuracy | ~99.7% |

> Note: High accuracy reflects the synthetic, well-separated nature of this dataset. Real-world personality data would naturally be noisier.

## 🚀 Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/personality-predictor.git
cd personality-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

## 📁 Project Structure

```
personality-predictor/
├── app.py                    # Streamlit web app
├── requirements.txt          # Python dependencies
├── personality_model.pkl     # Trained SVM model
├── scaler.pkl                 # StandardScaler used in training
├── label_encoder.pkl          # Encodes personality labels
├── feature_names.pkl          # Ordered list of feature names
├── notebooks/                 # Model training notebooks (Colab)
└── README.md
```

## 🧠 How It Works

1. User answers questions about themselves in natural language (e.g. "Loves parties" vs "Dislikes parties")
2. Answers are mapped to numerical scores the model was trained on
3. Features are scaled using the same `StandardScaler` from training
4. The SVM model predicts the personality type and returns class probabilities
5. Results are displayed with a color-coded card and confidence chart

## 📈 Future Improvements

- Add SHAP-based explainability for individual predictions
- Collect real-world validation data
- Add a personality trends dashboard for aggregated user submissions

## 📄 License

This project uses a synthetic dataset released under Apache 2.0. Code in this repository is available for educational and portfolio purposes.

## 👤 Author

Built by [ SHAH ZAIN ] as part of a machine learning portfolio project.
