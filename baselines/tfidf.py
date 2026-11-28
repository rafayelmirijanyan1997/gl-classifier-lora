"""TF-IDF on character n-grams + logistic regression.

    python -m baselines.tfidf
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from glc.metrics import load_split, save_preds, score


def build(c):
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(C=c, max_iter=2000),
    )


def main():
    train, val, test = load_split("train"), load_split("val"), load_split("test")


    best_c = None
    best_val_f1 = -1
    for c in (0.3, 1, 3, 10, 30):
        model = build(c)
        model.fit(train["description"], train["account"])
        val_preds = model.predict(val["description"])
        val_scores = score(val["account"], val_preds)
        print(f"C={c}: val macro-F1={val_scores['macro_f1']:.4f}")
        if val_scores["macro_f1"] > best_val_f1:
            best_val_f1 = val_scores["macro_f1"]
            best_c = c

    model = build(best_c)
    model.fit(train["description"], train["account"])
    test_preds = model.predict(test["description"])
    test_scores = score(test["account"], test_preds)
    print(f"Test accuracy={test_scores['accuracy']:.4f}, macro-F1={test_scores['macro_f1']:.4f}")
    save_preds("tfidf", test, test_preds)


if __name__ == "__main__":
    main()