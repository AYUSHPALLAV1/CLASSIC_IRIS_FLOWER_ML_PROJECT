"""Reproducible Iris baseline using the CSV installed by scikit-learn."""
import csv
import math
import random
from collections import Counter, defaultdict
from importlib.util import find_spec
from pathlib import Path
from statistics import mean, pstdev


def evaluate(path):
    groups = defaultdict(list)
    with path.open(encoding="utf8", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        for row in rows:
            groups[int(row[-1])].append(tuple(map(float, row[:-1])))
    if sorted(map(len, groups.values())) != [50, 50, 50]:
        raise ValueError("Expected three classes of 50 samples each")
    train, test = [], []
    rng = random.Random(42)
    for label, points in sorted(groups.items()):
        rng.shuffle(points)
        train.extend((p, label) for p in points[:40])
        test.extend((p, label) for p in points[40:])
    columns = list(zip(*(p for p, _ in train)))
    centers = list(map(mean, columns))
    scales = list(map(pstdev, columns))

    def transform(vector):
        return [(x - m) / s for x, m, s in zip(vector, centers, scales)]

    reference = [(transform(p), y) for p, y in train]
    matrix = [[0]*3 for _ in range(3)]
    for point, label in test:
        point = transform(point)
        nearest = sorted((math.dist(point, p), y) for p, y in reference)[:5]
        prediction = Counter(y for _, y in nearest).most_common(1)[0][0]
        matrix[label][prediction] += 1
    return matrix


if __name__ == "__main__":
    package = find_spec("sklearn")
    if package is None:
        raise SystemExit("Install scikit-learn to provide iris.csv")
    matrix = evaluate(Path(package.origin).parent / "datasets/data/iris.csv")
    print("Rows = true labels, columns = predictions")
    print(*matrix, sep="\n")
    print("Correct:", sum(row[i] for i, row in enumerate(matrix)), "/ 30")
