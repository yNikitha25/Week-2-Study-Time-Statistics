"""Reproduce the sheet's one-parameter gradient descent and learning-rate trial."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


def train_one_weight(rate, number_of_steps=12):
    """Run gradient descent from w=0 and return each pre-update state."""
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    weight = 0.0
    history = []
    for step in range(number_of_steps):
        residual = weight * x - y
        loss = np.mean(residual ** 2)
        gradient = 2 * np.mean(x * residual)
        history.append((step, weight, loss))
        weight -= rate * gradient
    return history, weight


def main():
    lines = ["One-weight gradient descent (supplied sheet)", "x = [1, 2, 3]; y = [2, 4, 6]; initial weight = 0"]
    plt.figure(figsize=(8, 5))
    for rate in [0.01, 0.05, 0.3]:
        history, learned_weight = train_one_weight(rate)
        lines.append(f"\nLearning rate {rate}:")
        lines.append("step weight loss")
        for step, weight, loss in history:
            lines.append(f"{step:>4} {weight:.4f} {loss:.4f}")
        lines.append(f"Learned weight after 12 updates: {learned_weight:.4f}")
        plt.plot([step for step, _, _ in history], [loss for _, _, loss in history], marker="o", label=f"rate = {rate}")
    plt.xlabel("Step")
    plt.ylabel("Mean squared error")
    plt.title("One-weight gradient descent loss histories")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "one_weight_loss_histories.png", dpi=160)
    plt.close()
    result = "\n".join(lines) + "\n"
    (OUTPUT_FOLDER / "one_weight_results.txt").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
