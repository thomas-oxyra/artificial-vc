# Artificial VC

**Can a machine tell, from a startup's pitch alone, which startups are more likely to die?**

A first machine learning project: a text classifier trained on Y Combinator startups that ranks pitches by risk, plus a small Streamlit app to try it. The honest answer so far: there is a signal, but it is weak.

## Research question

Are there patterns in startup pitches that are linked to a startup's survival? This matters because, if some patterns are recognisable, founders could use them to rework their pitch (and so their idea), and a VC could use them to sort a pile of applications.

This is an exploration, not a tool to make investment decisions.

## Data

- Source: the public [yc-oss API](https://github.com/yc-oss/api), which lists every company funded by Y Combinator (6,417 startups when I ran the project).
- Period kept: batches from **2012 to 2020**. More recent startups have not had time to die, so they would make the dead rate look artificially low.
- Target: `1` if the startup's status is `Inactive` (dead), `0` otherwise (`Active`, `Acquired`, `Public`).
- Text used: the `one_liner` and the `long_description`, concatenated.
- About 29% of the startups kept are dead, so the classes are imbalanced.

## Method

1. Load the data from the YC API.
2. Keep batches from 2012 to 2020 and build the target.
3. Split into train (80%) and test (20%), stratified, `random_state=42`.
4. Turn the text into numbers with `TfidfVectorizer` (English stop words, 5,000 words maximum, a word must appear in at least 5 pitches). The vectoriser is fitted **on the train set only**, to avoid leakage.
5. Baseline: `DummyClassifier(strategy="most_frequent")`, which always answers "alive".
6. Models: `LogisticRegression` (with `class_weight="balanced"`) and `RandomForestClassifier`, compared with the AUC on the test set.
7. Inspect the words with the largest weights to look for suspicious features.

## Results

| Model | Features | AUC train | AUC test |
|---|---|---|---|
| Baseline (`DummyClassifier`) | none | 0.50 | 0.50 |
| Logistic regression | sector + year | n/a | 0.62 |
| **Logistic regression** | **pitch (TF-IDF)** | **0.96** | **0.65** |
| Random forest (no depth limit) | pitch (TF-IDF) | 1.00 | 0.64 |
| Random forest, depth 3 / 8 / 20 | pitch (TF-IDF) | 0.90 / 0.96 / 0.99 | 0.60 / 0.59 / 0.61 |

The baseline and the sector + year model both reach 0.71 accuracy, only because they answer "alive" for every startup (they flag no dead startup). Accuracy is therefore misleading here, and I use the AUC.

**Interpretation.** Given one startup that died and one that survived, the logistic regression gives the higher risk to the one that died in about 65% of cases (0.65 AUC), against 50% for a coin flip. There is a real signal in the pitch, but it is weak.

I kept the logistic regression rather than the random forest: its test score is comparable (0.65 against 0.64, a difference within the noise), it overfits a little less, it is much simpler, and its weights can be read, which is how I found a leakage problem (see below).

## Limitations

- **The AUC is low** (0.65), and the test set is small (about 430 startups, so roughly ±0.03 on the AUC). Differences of a few points between models are not significant.
- **The pitches are not the original ones.** The dataset only contains the *current* descriptions, which may have been rewritten. For example, many startups from the 2010s now mention "AI", which they did not at the time. Rewriting a pitch is itself a sign that the company is alive.
- **Data leakage in the words.** The word `acquired` has a large negative weight (it points to "alive"): descriptions of acquired companies say they were acquired, and acquired companies are not counted as dead. The model reads the end of the story. I kept it in the model and I flag it here.
- **Selection bias.** Only startups accepted by Y Combinator are included. The model has never seen the pitches that were rejected, so it cannot be applied to a VC's whole pile of applications.
- **The pitch is only one factor.** Team, market, timing and luck are not in the data.
- **Temporal drift.** The model may describe what worked up to 2020. The rules have changed since.
- **No validation set.** I compared models on the test set, so the reported test scores are slightly optimistic. Hyperparameters were not tuned.

## How to run

```bash
git clone https://github.com/YOUR-USERNAME/vc-artificiel.git
cd vc-artificiel
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Open `tp.ipynb` and run all the cells. The data is downloaded automatically from the YC API, and the last cells save the model to `modele.joblib`.
2. Launch the app:

```bash
streamlit run app.py
```

## What I learned

- Always compare to a **baseline**: a model with 71% accuracy can be useless.
- **Accuracy vs AUC**: accuracy depends on a threshold, the AUC measures how well the model ranks.
- **Data leakage**: a feature is only valid if it would have been known when the decision is made.
- **Overfitting**: a train score close to 1 with a much lower test score means the model memorised the data.
- Fit the preprocessing (TF-IDF) on the train set only.

## Next steps

- Predict a more actionable target, such as raising a Series A within a fixed horizon (this needs funding data from another source).
- Use sentence embeddings instead of TF-IDF.
- Use a temporal split (train on earlier batches, test on later ones), and a validation set or cross-validation.
- Build a custom web interface (FastAPI backend and an HTML page).