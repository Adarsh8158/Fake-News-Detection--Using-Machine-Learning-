# Fake News Detection using Machine Learning

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://fake-news-detector-adarsh.streamlit.app)
[![Tests](https://github.com/Adarsh8158/Fake-News-Detection--Using-Machine-Learning-/actions/workflows/tests.yml/badge.svg)](https://github.com/Adarsh8158/Fake-News-Detection--Using-Machine-Learning-/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A TF-IDF + Logistic Regression classifier that labels news articles as **Real** or **Fake**, with a Streamlit app that explains *why*: it shows the words that pushed the prediction in each direction, plus simple writing-style signals.

**Try it live: [fake-news-detector-adarsh.streamlit.app](https://fake-news-detector-adarsh.streamlit.app)**
*(Free hosting: if the app is asleep, click "Wake up" and wait a few seconds.)*

![App screenshot](docs/app-screenshot.png)

## Highlights

- **98.9% accuracy, 98.9% F1** on a held-out test set of 998 articles (ISOT dataset)
- **Explainable predictions:** each word's impact = its TF-IDF weight × the model coefficient
- **Three input modes:** paste text, import an article from a URL, or upload a CSV for batch prediction
- **Leakage check:** a script that tests whether the score depends on dataset shortcuts such as the `(Reuters)` tag
- **17 unit tests** and a GitHub Actions workflow that runs them on every push

## Results

Held-out evaluation on 998 articles (500 Fake, 498 Real), taken from `reports/metrics.json`:

| Metric (Real = positive class) | Value |
|---|---|
| Accuracy | 98.9% |
| Precision | 98.6% |
| Recall | 99.2% |
| F1-score | 98.9% |

![Confusion matrix](reports/confusion_matrix.png)

The model is trained on a train split and evaluated on a separate test split, so the test articles were not seen in training. Please read the limitations below before trusting these numbers.

## How It Works

1. **Cleaning:** lowercase, remove URLs, HTML tags, punctuation and digits.
2. **TF-IDF:** each article becomes a weighted word vector (1-2 word n-grams, 50,000 features). With smooth idf, the weight of term *t* in document *d* is

   `tf-idf(t, d) = tf(t, d) × ( ln((1 + N) / (1 + df(t))) + 1 )`

   where *N* is the number of documents and *df(t)* is how many of them contain *t*.
3. **Classifier:** Logistic Regression outputs the probability that the article is Real or Fake (Real = 1, Fake = 0).
4. **Explanation:** for the words in the article, impact = TF-IDF weight × coefficient. Negative impact points to Fake, positive to Real, and the top words are highlighted in the app.

## Quick Start

Requires Python 3.11 or newer. A trained model is already included in `models/`.

```bash
git clone https://github.com/Adarsh8158/Fake-News-Detection--Using-Machine-Learning-.git
cd Fake-News-Detection--Using-Machine-Learning-

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
streamlit run app.py
```

On Windows you can also double-click `run.bat`.

`scikit-learn` is pinned to `1.8.0` because the saved model was created with that version. If you use another version and see a warning when loading the model, run `python src/train.py` to create a model with your own version.

## Training and Testing

**Dataset:** [ISOT Fake News dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset): `True.csv` (real articles from Reuters) and `Fake.csv` (articles from sites flagged as unreliable). The files are over 100 MB together, so they are not stored in this repo. Download them and put both in the `data/` folder. See the Kaggle page for the dataset's source and terms of use.

**Retrain and evaluate** (needs `True.csv` and `Fake.csv`):

```bash
python src/train.py
```

This uses the first 2,000 rows of each file (4,000 articles, minus empty and duplicate texts) and a 75/25 stratified split. It overwrites `models/fake_news_model.pkl`, `reports/metrics.json` and `reports/confusion_matrix.png`. Use `--sample-size` to change the amount of data, or `--use-saved-model` to evaluate the existing model without retraining.

**Run the tests** (they do not need the large CSV files):

```bash
python -m unittest discover -s tests
```

The tests cover text cleaning, edge cases (empty, non-English and very long input), the Real/Fake label mapping, the leakage-check helpers, and a small training smoke test on `data/sample_news.csv`.

## Robustness Check (Dataset Leakage)

ISOT has well-known shortcuts: most real articles start with a source tag like `CITY (Reuters) -`. A model can score very high by learning these instead of anything about truthfulness. `src/leakage_check.py` trains the model three times to measure this:

| Variant | Accuracy | Fake precision | Fake recall | Fake F1 |
|---|---|---|---|---|
| Baseline (raw text) | 98.9% | 99.2% | 98.6% | 98.9% |
| `(Reuters)` tag removed | 98.8% | 99.4% | 98.2% | 98.8% |
| Reuters + other source tags removed | 98.7% | 99.2% | 98.2% | 98.7% |

Removing the source tags lowers accuracy by only 0.2 percentage points, so the score does not depend on the `(Reuters)` tag. The model still uses other source and style cues: for example "said", weekday names and "washington" point to Real, while "image", "video" and "gop" point to Fake.

```bash
python src/leakage_check.py                  # same sample as train.py
python src/leakage_check.py --sample-size 0  # all articles
python src/leakage_check.py --external data/other.csv --text-col text --label-col label --real-value 1
```

Results are saved to `reports/leakage_check_results.json`.

## Known Limitations

- **It shows a statistical guess, not a verdict.** "Real" means "looks like ISOT's real articles" and "Fake" means "looks like ISOT's fake articles".
- **It does not check facts.** The model reads vocabulary and style only, so it is not a fact-checker.
- **A high score on ISOT is not proof of general ability.** It shows the model separates ISOT's two sources well, not that it detects misinformation in general. It has not been tested on a different dataset.
- **It may not generalise** to other news sources, topics or time periods without retraining and testing on data from those sources.
- **The training sample is the first rows of each file,** not a random sample, so it may not represent the whole dataset.
- **URL import can fail** on websites that block automated requests.

## Project Structure

```
├── app.py                        # Streamlit app
├── src/
│   ├── preprocess.py             # text cleaning and style signals
│   ├── train.py                  # training and evaluation
│   ├── explain.py                # prediction and word-level explanations
│   └── leakage_check.py          # robustness check
├── models/fake_news_model.pkl    # trained model
├── data/
│   ├── sample_news.csv           # small sample for quick tests
│   └── README.md                 # dataset download instructions
├── reports/                      # metrics.json, confusion matrix, leakage results
├── tests/                        # unit tests
├── docs/app-screenshot.png
├── 01_NLP_Basics.ipynb           # notebook: NLP basics
├── requirements.txt
├── run.bat                       # starts the app on Windows
└── .github/workflows/tests.yml   # runs the tests on every push
```

## Tech Stack

Python · scikit-learn · pandas · NumPy · Streamlit · Plotly · Matplotlib · Seaborn · BeautifulSoup

## Author

**Adarsh Yadav** — BSc Data Science student, Mumbai
GitHub: [Adarsh8158](https://github.com/Adarsh8158) · LinkedIn: [adarsh-yadav](https://www.linkedin.com/in/adarsh-yadav-49225140b)

## License

MIT. See [LICENSE](LICENSE).
