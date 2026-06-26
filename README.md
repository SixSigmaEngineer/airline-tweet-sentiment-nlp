# Airline Tweet Sentiment Analysis — NLP

Customer tweets are a real-time signal of service quality. This project classifies airline tweets as **negative, neutral, or positive** using classic NLP: text cleaning, **TF-IDF** features, and several classifiers.

---

## Dataset

`data/airline_tweets.csv` — **2,913 labelled tweets**. The distribution is heavily skewed toward negative sentiment, which makes accuracy alone misleading and the **neutral class the hardest** to predict.

| Sentiment split | Why people complain |
|---|---|
| ![Sentiment distribution](images/sentiment_distribution.png) | ![Negative reasons](images/negative_reasons.png) |

![Tweet length](images/tweet_length.png)

Most distinctive words per sentiment:

![Top words](images/top_words.png)

---

## Approach

1. Clean tweets — strip URLs, `@mentions`, hashtags, punctuation; lowercase.
2. Vectorise with **TF-IDF** (unigrams + bigrams, 5k features).
3. Compare **Naive Bayes**, **Logistic Regression** (class-weighted), and **Random Forest**.
4. Evaluate with a per-class report and confusion matrix.

---

## Results

A reproducible **Multinomial Naive Bayes baseline reaches ~82% accuracy** (computed in this repo), driven largely by the negative-tweet majority. Per-class performance shows the real challenge:

![Confusion matrix](images/confusion_matrix.png)

| Class | Baseline F1 |
|---|---|
| Negative | 0.90 |
| Positive | 0.51 |
| Neutral | 0.17 |

The **neutral class overlaps** with both extremes; TF-IDF bigrams plus class-weighted Logistic Regression in the notebook lift balanced performance. **'Customer Service Issue'** and **'Late Flight'** drive most negative sentiment — clear operational targets.

---

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/airline_sentiment.ipynb
```

**Stack:** Python · scikit-learn (TF-IDF) · pandas · seaborn
