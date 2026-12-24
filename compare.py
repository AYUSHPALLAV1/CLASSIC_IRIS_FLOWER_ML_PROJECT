"""Fixed, paired repeated cross-validation on Iris."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    x, y = load_iris(return_X_y=True)
    splits = list(RepeatedStratifiedKFold(
        n_splits=5, n_repeats=5, random_state=42
    ).split(x, y))
    for model in (KNeighborsClassifier(5), LogisticRegression(max_iter=500),
                  RandomForestClassifier(n_estimators=100, random_state=42)):
        scores = []
        for train, test in splits:
            assert not np.intersect1d(train, test).size
            pipeline = make_pipeline(StandardScaler(), model)
            pred = pipeline.fit(x[train], y[train]).predict(x[test])
            scores.append([accuracy_score(y[test], pred),
                           f1_score(y[test], pred, average="macro")])
        assert len(scores) == 25 and np.isfinite(scores).all()
        print(type(model).__name__, "accuracy, macro-F1",
              "mean", np.mean(scores, axis=0), "SD", np.std(scores, axis=0))


if __name__ == "__main__":
    main()
