"""Reproduce the NumPy and scalar gradient-descent walkthrough supplied by the user."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


def main():
    # NumPy examples from the supplied walkthrough.
    x = np.array([2, 4, 6])
    mean_value = x.mean()
    variance_value = x.var()  # NumPy's default is population variance (ddof=0).
    dot_value = np.dot([2, 3], [4, 5])
    correlation_value = np.corrcoef(x, x * 2)[0, 1]

    # Follow the walkthrough's update rule for five steps.
    weight = 3.0
    learning_rate = 0.1
    step_results = []
    for step in range(5):
        weight -= learning_rate * 2 * weight
        loss = weight * weight
        step_results.append((step, weight, loss))

    lines = [
        "Hands-On Code Walkthrough Reproduction",
        "Inputs: x = [2, 4, 6]; dot-product vectors = [2, 3] and [4, 5]",
        f"Mean: {mean_value:g} Variance: {variance_value:.6f}",
        f"Dot: {dot_value:g}",
        f"Correlation: {correlation_value:.6f}",
        "Gradient descent (step, weight, weight squared):",
    ]
    for step, current_weight, loss in step_results:
        lines.append(f"{step} {current_weight:.3f} {loss:.3f}")

    result_text = "\n".join(lines) + "\n"
    (OUTPUT_FOLDER / "walkthrough_results.txt").write_text(result_text, encoding="utf-8")
    print(result_text, end="")

    plt.figure(figsize=(8, 5))
    steps = [step for step, _, _ in step_results]
    losses = [loss for _, _, loss in step_results]
    plt.plot(steps, losses, marker="o", color="#3157a4")
    plt.xlabel("Step")
    plt.ylabel("Loss (weight squared)")
    plt.title("Supplied Walkthrough: Loss by Step")
    plt.xticks(steps)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "gradient_descent_loss_walkthrough.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
