<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=220&section=header&text=Introduction%20to%20AI%20-%20Labs&fontSize=44&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=AI-101L%20%7C%20From%20environment%20setup%20to%20agentic%20AI&descAlignY=58&descSize=17" alt="header" width="100%"/>
![Course](https://img.shields.io/badge/Course-AI--101L-2c5364?style=for-the-badge)
![University](https://img.shields.io/badge/University%20of%20Lahore-BS%20Robotics%20%26%20AI-0f2027?style=for-the-badge)
![Labs](https://img.shields.io/badge/Labs-9%20of%2010%20included-success?style=for-the-badge)
 
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat-square&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Deployment-009688?style=flat-square&logo=fastapi&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-NLP-09A3D5?style=flat-square&logo=spacy&logoColor=white)
![CrewAI](https://img.shields.io/badge/CrewAI-Multi--Agent-FF5A50?style=flat-square)
![Git](https://img.shields.io/badge/Git-Branch%20per%20lab-F05032?style=flat-square&logo=git&logoColor=white)
 
**Arham** · BS Robotics & AI, University of Lahore · Instructor: **Dr. Muhammad Awais**
 
</div>
---
 
## 📖 About
 
A ten-lab journey through the practical side of AI: setting up a toolchain, collecting and exploring data, turning text and images into features, training regression and classification models, deploying a model as an API, building CNNs and sequence models, and finally orchestrating multiple LLM agents.
 
- ✅ Every notebook is executed, with real outputs saved.
- 🌿 Each lab was developed on its own branch and merged into `main`.
- 📝 Most labs include a detailed `report.md` and a lab-level `README.md` in their folder.
---
 
## 🗺️ Course Roadmap
 
```
 Setup ─► Data ─► Features ─► Regression ─► Classification ─► Deployment ─► CNNs ─► Seq2Seq ─► Agents
  Lab 1    Lab 2    Lab 3       Lab 4          Lab 5            Lab 6      Lab 7/8   Lab 9     Lab 10
```
 
---
 
## 🧪 Labs at a Glance
 
| # | Lab | Topic | Folder | Headline result |
|:-:|---|---|:-:|---|
| 1 | 🛠️ Setup | Anaconda, Jupyter, Git | [`lab01/`](./lab01) | `ai-lab` kernel (Python 3.11); Titanic inspected; two branches merged |
| 2 | 🕸️ Scraping & EDA | Web scraping, feature engineering, EDA | [`lab02/`](./lab02) | 5 articles scraped; spaCy + TextBlob features; TF-IDF analysis |
| 3 | 🔡 Features | Text and image feature extraction | [`lab03/`](./lab03) | BoW 3×11 matrix (24 with bigrams); 4,096-pixel image vectors |
| 4 | 📈 Regression | Simple and multiple linear regression | [`lab04/`](./lab04) | Salary R² ≈ 0.90; house price R² ≈ 0.998 |
| 5 | 🎯 Classification | Diabetes and Titanic | [`lab05/`](./lab05) | Diabetes 72.7%; Titanic tuned RF 81.0% vs 61.6% baseline |
| 6 | 🚀 Deployment | Model serving with FastAPI | [`lab06/`](./lab06) | 11/11 tests pass; ~8.5 ms per prediction |
| 7 | 🧱 CNN layers | Convolutional layers | – | Not included (no material provided) |
| 8 | ✍️ MNIST | Digit recognition with a CNN | [`lab08/`](./lab08) | 98.7% validation accuracy |
| 9 | 📝 Summarization | Seq2Seq LSTM + Bahdanau attention | [`lab09/`](./lab09) | Custom attention layer; BLEU-4 0.0202 (greedy) |
| 10 | 🤖 Agentic AI | Multi-agent system with CrewAI | [`lab10/`](./lab10) | 3-agent crew with a fact-check editor |
 
---
 
## 🔍 Lab Details
 
<details>
<summary><b>Lab 1 — Environment Setup: Anaconda, Jupyter and Git</b></summary>
<br>
- Created the `ai-lab` conda environment (Python 3.11), used as the Jupyter kernel across all labs.
- Loaded the Titanic dataset (891 × 15) from a URL. Missing values: `deck` 77.2%, `age` 19.9%, `embarked` 0.2%. Highest variability: `parch` (CV = 2.112), which matters for scale-sensitive models (k-NN, SVM, gradient descent).
- Practised Git branching on `lab01/exercises` and `lab01/homework`, both merged into `main`.
- **Home assignment:** reusable `inspect(path_or_url)` function, tested on Titanic and Iris.
</details>
<details>
<summary><b>Lab 2 — Web Scraping, Feature Engineering and EDA</b></summary>
<br>
- `scrape.py` collects 5 tech/AI-tools articles (browser User-Agent, 1 s delay, short pages skipped) using BeautifulSoup + lxml → `articles_raw.csv`.
- Linguistic features via spaCy (tokens, sentences, entities, nouns); sentiment via TextBlob (polarity, subjectivity).
- EDA: distributions, pair plot, and TF-IDF top-20 words per article.
- **Finding:** articles are positive-leaning and subjective (promotional listicles). With only 5 articles, correlations are not strong evidence.
</details>
<details>
<summary><b>Lab 3 — Text and Image Features</b></summary>
<br>
- **Bag-of-Words:** `CountVectorizer` gives a 3×11 count matrix. Bigrams (`ngram_range=(1,2)`) grow the vocabulary from 11 to 24.
- **Images:** grayscale (`L = 0.299R + 0.587G + 0.114B`), flattening, and resizing. `china.jpg` (640×427) is 273,280 values at full size, 4,096 at 64×64, 1,024 at 32×32.
- **Home assignment:** synthetic circles-vs-squares dataset (20 samples × 4,096 features). Training accuracy 1.0 vs cross-validation 0.5–0.75, a clear overfitting case.
</details>
<details>
<summary><b>Lab 4 — Linear Regression</b></summary>
<br>
- **Simple:** Salary from YearsExperience, R² ≈ 0.90, verified against the closed-form slope (cov/var). Cross-validation used because the test split is only 6 rows.
- **Multiple:** a house-prices dataset (R² ≈ 0.998) and `housing.csv`. Discusses why raw coefficients cannot be compared across differently scaled features.
</details>
<details>
<summary><b>Lab 5 — Classification (Diabetes and Titanic)</b></summary>
<br>
- **Diabetes:** logistic regression, 72.7% test accuracy (baseline 64.9%), recall 55.6%, ROC AUC 0.817, CV accuracy 77.1%. Glucose is the strongest predictor.
- **Titanic:** 38.4% survived (baseline 61.6%). Women 74.2% vs men 18.9%; 1st class 63.0%, 2nd 47.3%, 3rd 24.2%.
- Tree models overfit (98.3% train vs ~80% test). GridSearchCV picked Random Forest: **82.3% CV / 81.0% test**.
- Engineered features (FamilySize, IsAlone) did not help. Manual preprocessing and a `Pipeline` + `ColumnTransformer` gave nearly identical results (0.8231 vs 0.8216).
</details>
<details>
<summary><b>Lab 6 — Model Deployment with FastAPI</b></summary>
<br>
- SVC on four categorical Titanic features: 77.0% test accuracy vs 61.8% baseline.
- FastAPI service with `/health`, `/predict`, `/predict/pipeline`, `/predict/lenient` and `/metrics` (Prometheus counter and latency histogram). Malformed body → 422; unknown category → 400 with allowed values.
- **11/11 pytest tests pass.** Over 200 requests: `/predict` 8.5 ms average (p95 11.2 ms); `/predict/pipeline` 14.1 ms.
- `Dockerfile` provided for local use (not built in the lab environment).
```bash
pip install -r requirements.txt
python train_model.py
pytest
uvicorn app.main:app --port 8000   # docs at http://localhost:8000/docs
```
 
</details>
<details>
<summary><b>Lab 7 — CNN Layers</b></summary>
<br>
Not included in this repository because no material was provided for it.
 
</details>
<details>
<summary><b>Lab 8 — MNIST Digit Recognition (CNN)</b></summary>
<br>
- 42,000 labelled images, 80/20 stratified split. Architecture: Conv32 → MaxPool → Conv64 → MaxPool → Dense128 → Dropout 0.3 → Softmax (225,034 params).
- **99.4% train / 98.7% validation** after 10 epochs. Weakest classes: 8 and 9; most common confusion: 4 predicted as 9.
- A real handwritten "5" was predicted correctly after preprocessing (invert, crop, centre).
- Needs `train.csv` and `test.csv` (Kaggle Digit Recognizer) in `lab08/data/` to rerun; not committed because of size (127 MB).
</details>
<details>
<summary><b>Lab 9 — Abstractive Summarization with Seq2Seq LSTMs + Attention</b></summary>
<br>
- Amazon Fine Food Reviews: 6,055 train / 1,498 validation rows, trained on CPU only. 3-layer LSTM encoder, LSTM decoder, Bahdanau attention (latent and embedding dim 128).
- **Debugging story 1:** the tutorial's attention layer used an incompatible TensorFlow API, so it was rewritten as a vectorized Bahdanau layer and sanity-tested.
- **Debugging story 2:** mode collapse ("great" predicted for most inputs), traced to a skewed target vocabulary.
- BLEU-4 (greedy, N=200): 0.0202. Beam search improved it modestly (k=3: 0.0213, k=5: 0.0223) at about 3× the runtime.
- Ablation: removing attention was competitive on this small dataset (a small-data effect, not a general claim). BLEU's blindness to meaning is shown with a concrete opposite-sentiment example.
</details>
<details>
<summary><b>Lab 10 — Agentic AI: Multi-Agent System with CrewAI</b></summary>
<br>
- **Agent 1, Senior Researcher:** searches the web (Serper) and writes a structured report.
- **Agent 2, Senior Writer:** turns the report into a 4-paragraph article, marking opinion vs fact.
- **Agent 3, Fact-Check Editor (extra credit):** flags unsupported claims and returns a corrected article. It caught the Writer adding unsupported opinions.
- Verified exactly one Serper call per topic run; compared temperature 0.0 vs 1.0; a no-search bonus run demonstrates hallucination.
- Gemini and Serper keys live in Colab Secrets, never hardcoded.
```
        ┌──────────────┐     report     ┌─────────────┐    article    ┌──────────────────┐
topic ─►│  Researcher  │ ─────────────► │   Writer    │ ────────────► │ Fact-Check Editor │─► final
        │ (Serper web) │                │ (no search) │               │ (vs. research)    │
        └──────────────┘                └─────────────┘               └──────────────────┘
```
 
</details>
---
 
## 🧰 Tech Stack
 
| Area | Tools |
|---|---|
| Environment | Anaconda, Jupyter, Git |
| Data and EDA | pandas, NumPy, BeautifulSoup, lxml, matplotlib |
| NLP | spaCy, TextBlob, scikit-learn (CountVectorizer, TF-IDF) |
| Classical ML | scikit-learn (regression, classification, pipelines, GridSearchCV) |
| Deep learning | TensorFlow / Keras (CNN, Seq2Seq LSTM, attention) |
| Deployment | FastAPI, uvicorn, pytest, Prometheus, Docker |
| Agentic AI | CrewAI, Gemini, Serper |
 
---
 
## 🚀 Getting Started
 
```bash
git clone <this-repo-url>
cd <repo-folder>
 
conda activate ai-lab        # Python 3.11 environment from Lab 1
jupyter notebook
```
 
Each lab folder is self-contained. Open its notebook, or follow the "How to run" section in the lab's own `README.md`. Per-lab details are in each folder's `report.md` where one exists.
 
> **Note:** Lab 8 needs the Kaggle Digit Recognizer `train.csv` / `test.csv` in `lab08/data/`. Lab 10 needs `Google_API` and `Serper_API` in Colab Secrets.
 
---
 
## 📂 Repository Structure
 
```
.
├── lab01/   Environment setup
├── lab02/   Web scraping and EDA
├── lab03/   Text and image features
├── lab04/   Linear regression
├── lab05/   Classification
├── lab06/   FastAPI deployment
├── lab08/   MNIST CNN
├── lab09/   Seq2Seq summarization
├── lab10/   CrewAI multi-agent system
└── README.md
```
 
---
 
<div align="center">
**Arham** · BS Robotics & AI · University of Lahore
 
![Made with Python](https://img.shields.io/badge/Made%20with-Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success?style=flat-square)
 
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=120&section=footer" alt="footer" width="100%"/>
</div>
 
