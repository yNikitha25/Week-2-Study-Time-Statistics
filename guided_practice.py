"""Compute the eight guided-practice examples supplied in the lesson sheet."""
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


def main():
    lines = ["Guided practices 2.1–2.8 (computed outputs)"]

    # 2.1 Weighted score and the changed third feature.
    features = np.array([2, 5, 1])
    weights = np.array([3, 0.5, -2])
    lines.append(f"2.1 Weighted score: {np.dot(features, weights) + 4:.6f}; changed third feature to 3: {np.dot([2, 5, 3], weights) + 4:.6f}")

    # 2.2 Matrix multiplication in both orders.
    matrix_a = np.array([[1, 2], [0, 3]])
    matrix_b = np.array([[4, 1], [2, 5]])
    lines.append(f"2.2 AB: {np.matmul(matrix_a, matrix_b).tolist()}; BA: {np.matmul(matrix_b, matrix_a).tolist()}")

    # 2.3 Joint and conditional probabilities.
    lines.append(f"2.3 P(mobile and failed): {8 / 80:.6f}; P(failed | mobile): {8 / 20:.6f}; after 12 more mobile successes: {8 / 32:.6f}")

    # 2.4 Descriptive mean for the stated sample and the changed mixture.
    response_times = np.array([100, 110, 120, 130, 140])
    lines.append(f"2.4 Sample mean: {response_times.mean():.6f} ms; after adding 300 ms: {np.append(response_times, 300).mean():.6f} ms")

    # 2.5 Population and sample spread, then shift all observations by 10.
    values = np.array([3, 3, 9, 9], dtype=float)
    shifted_values = values + 10
    lines.append(f"2.5 Mean: {values.mean():.6f}; population variance: {values.var():.6f}; sample variance: {values.var(ddof=1):.6f}; population SD: {values.std():.6f}; shifted mean: {shifted_values.mean():.6f}; shifted population variance: {shifted_values.var():.6f}")

    # 2.6 A symmetric nonlinear pattern and a positive linear replacement.
    x_values = np.array([-2, -1, 0, 1, 2], dtype=float)
    nonlinear_y = x_values ** 2
    linear_y = 3 * x_values
    lines.append(f"2.6 corr(x, x squared): {np.corrcoef(x_values, nonlinear_y)[0, 1]:.6f}; corr(x, 3x): {np.corrcoef(x_values, linear_y)[0, 1]:.6f}")

    # 2.7 Finite-difference derivative compared with the exact derivative.
    finite_difference = ((2.01 ** 3) - (2 ** 3)) / 0.01
    larger_step_difference = ((2.1 ** 3) - (2 ** 3)) / 0.1
    exact_derivative = 3 * (2 ** 2)
    lines.append(f"2.7 finite difference h=0.01: {finite_difference:.4f}; exact derivative: {exact_derivative:.4f}; finite difference h=0.1: {larger_step_difference:.4f}")

    # 2.8 Three updates using the gradient of w squared.
    weight = 8.0
    learning_rate = 0.25
    update_states = []
    for _ in range(3):
        weight -= learning_rate * 2 * weight
        update_states.append((weight, weight ** 2))
    alternating_weight = 8.0
    alternating_states = []
    for _ in range(2):
        alternating_weight -= 1.0 * 2 * alternating_weight
        alternating_states.append((alternating_weight, alternating_weight ** 2))
    lines.append(f"2.8 rate=0.25 (weight, loss): {[(round(w, 6), round(loss, 6)) for w, loss in update_states]}; rate=1.0: {[(round(w, 6), round(loss, 6)) for w, loss in alternating_states]}")

    result = "\n".join(lines) + "\n"
    (OUTPUT_FOLDER / "guided_practice_results.txt").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
