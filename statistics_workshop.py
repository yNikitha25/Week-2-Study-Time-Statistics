"""Numerical statistics workshop from the supplied hands-on sheet."""
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


def main():
    hours = np.array([1, 2, 3, 4, 5], dtype=float)
    scores = np.array([40, 52, 63, 72, 88], dtype=float)
    with_outlier = hours.copy()
    with_outlier[-1] = 25

    lines = [
        "Statistics workshop (supplied sheet)",
        f"Hours: {hours.tolist()}",
        f"Scores: {scores.tolist()}",
        f"Mean: {hours.mean():.6f}",
        f"Median: {np.median(hours):.6f}",
        f"Population variance: {hours.var():.6f}",
        f"Sample variance: {hours.var(ddof=1):.6f}",
        f"Population standard deviation: {hours.std():.6f}",
        f"Sample standard deviation: {hours.std(ddof=1):.6f}",
        f"Population covariance: {np.cov(hours, scores, ddof=0)[0, 1]:.6f}",
        f"Correlation: {np.corrcoef(hours, scores)[0, 1]:.6f}",
        f"Outlier hours: {with_outlier.tolist()}",
        f"Outlier mean: {with_outlier.mean():.6f}",
        f"Outlier median: {np.median(with_outlier):.6f}",
        f"Outlier population variance: {with_outlier.var():.6f}",
    ]
    result = "\n".join(lines) + "\n"
    (OUTPUT_FOLDER / "statistics_workshop_results.txt").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
