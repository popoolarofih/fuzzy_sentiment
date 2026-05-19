# Sentiment Analysis Based on Fuzzy Logic
**B.Sc. Computer Science Project — Samuel Emeka Ogbonna**
Department of Computer Science, Federal University of Agriculture, Abeokuta (FUNAAB)

---

## Overview
This project implements a **Mamdani Fuzzy Inference System** for sentiment analysis.
Instead of crisp binary classification (positive/negative), the system produces a
**continuous sentiment score** on [0, 1] that captures the gradational and ambiguous
nature of human language.

### System Pipeline
```
Raw Text → Preprocessing → Feature Extraction → Fuzzification →
Fuzzy Inference (45 rules) → Aggregation → Defuzzification → Sentiment Score
```

---

## Project Structure
```
fuzzy_sentiment/
├── app.py                    # Flask web application
├── evaluate_model.py         # Evaluation script (runs on IMDB dataset)
├── download_dataset.py       # Dataset downloader
├── requirements.txt          # Python dependencies
├── README.md
│
├── utils/
│   ├── preprocessor.py       # NLP pipeline (clean, tokenize, lemmatize, negation)
│   ├── feature_extractor.py  # AFINN lexicon features (SS, ND, IR)
│   ├── fuzzy_engine.py       # Mamdani FIS (membership fns, rule base, inference)
│   └── visualizer.py         # Chart generation (matplotlib → base64 PNG)
│
├── models/
│   └── evaluation_report.json  # Generated after running evaluate_model.py
│
├── data/
│   └── IMDB_Dataset.csv        # Downloaded automatically
│
├── templates/
│   ├── base.html
│   ├── index.html              # Main analysis interface
│   ├── evaluation.html         # Model evaluation page
│   └── about.html              # About page
│
└── static/
    ├── css/style.css
    └── js/main.js
```

---

## Setup & Installation

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download NLTK data (first run only)
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt_tab')
```

### 4. Download dataset
```bash
python download_dataset.py
```
This downloads the IMDB 50K dataset from Hugging Face. If the download fails
(e.g. no internet), a synthetic 5,000-sample dataset is created automatically.

**Alternatively**, download `IMDB_Dataset.csv` from Kaggle:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
and place it in the `data/` folder.

### 5. Run the Flask app
```bash
python app.py
```
Open your browser at: **http://localhost:5000**

### 6. (Optional) Run model evaluation
```bash
python evaluate_model.py
```
This evaluates the fuzzy system on 500 IMDB reviews and saves
`models/evaluation_report.json`. Results can be viewed at **/evaluation**.

---

## API Usage

### Single text analysis
```bash
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "This film is absolutely wonderful and brilliantly directed!"}'
```

### Batch analysis (up to 20 texts)
```bash
curl -X POST http://localhost:5000/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great movie!", "Terrible film.", "It was okay."]}'
```

---

## Fuzzy System Details

### Input Features
| Feature | Symbol | Description |
|---------|--------|-------------|
| Sentiment Score | SS | AFINN lexicon score, normalised to [0,1] |
| Negation Density | ND | Proportion of negated tokens |
| Intensifier Ratio | IR | Ratio of intensifiers/downtoners to content words |

### Output Variable
| Score Range | Label |
|-------------|-------|
| 0.00 – 0.20 | Very Negative |
| 0.20 – 0.40 | Negative |
| 0.40 – 0.60 | Neutral |
| 0.60 – 0.80 | Positive |
| 0.80 – 1.00 | Very Positive |

### Inference
- **Type**: Mamdani
- **Rules**: 45 IF-THEN rules
- **Implication**: Minimum (min)
- **Aggregation**: Maximum (max)
- **Defuzzification**: Centroid (centre of gravity)

---

## References
- Zadeh, L. A. (1965). Fuzzy sets. *Information and Control*, 8(3), 338–353.
- Maas et al. (2011). Learning word vectors for sentiment analysis. *ACL-HLT 2011*.
- Mamdani, E. H. & Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller.
- Liu, B. (2015). *Sentiment Analysis: Mining Opinions, Sentiments, and Emotions*. Cambridge University Press.
