from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_TITLE = "Mathematics & Statistics for Machine Learning – Study-time Statistics (Week 2)"
OUTPUT_FOLDER = Path(__file__).resolve().parent / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


def calculate_summary(values):
    """Return basic descriptive statistics for a one-dimensional array."""
    return {
        "mean": np.mean(values),
        "median": np.median(values),
        "population_variance": np.var(values, ddof=0),
        "sample_variance": np.var(values, ddof=1),
        "population_standard_deviation": np.std(values, ddof=0),
        "sample_standard_deviation": np.std(values, ddof=1),
    }


def train_linear_model(features, targets, learning_rate, iterations):
    """Fit a line with gradient descent; features are already standardized."""
    number_of_rows = len(features)
    slope = 0.0
    intercept = 0.0
    losses = []

    for iteration in range(iterations):
        predictions = slope * features + intercept
        errors = predictions - targets
        loss = np.mean(errors ** 2)
        losses.append(loss)

        slope_gradient = (2 / number_of_rows) * np.sum(errors * features)
        intercept_gradient = (2 / number_of_rows) * np.sum(errors)
        slope -= learning_rate * slope_gradient
        intercept -= learning_rate * intercept_gradient

    final_predictions = slope * features + intercept
    final_loss = np.mean((final_predictions - targets) ** 2)
    return slope, intercept, losses, final_loss


def format_summary(summary):
    return "\n".join(f"  {name.replace('_', ' ').title()}: {value:.6f}" for name, value in summary.items())


def main():
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

    study_summary = calculate_summary(study_hours)
    dot_product = np.dot(study_hours, quiz_marks)
    covariance_matrix = np.cov(study_hours, quiz_marks, ddof=1)
    correlation_matrix = np.corrcoef(study_hours, quiz_marks)

    # Center and scale the input so both requested learning rates can be compared
    # on a well-conditioned feature. The target remains in quiz-mark units.
    standardized_hours = (study_hours - np.mean(study_hours)) / np.std(study_hours)
    learning_rates = [0.01, 0.1]
    histories = {}
    model_results = {}
    for learning_rate in learning_rates:
        slope, intercept, losses, final_loss = train_linear_model(
            standardized_hours, quiz_marks, learning_rate, 1000
        )
        histories[learning_rate] = losses
        model_results[learning_rate] = (slope, intercept, final_loss)

    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_summary = calculate_summary(outlier_hours)

    constant_values = np.full(8, 5.0)
    constant_variance = np.var(constant_values, ddof=0)
    constant_standard_deviation = np.std(constant_values, ddof=0)
    # Correlation divides by the product of standard deviations. If either is
    # zero, correlation is undefined, so report None instead of dividing by zero.
    constant_correlation = None
    if np.std(constant_values) != 0 and np.std(quiz_marks) != 0:
        constant_correlation = np.corrcoef(constant_values, quiz_marks)[0, 1]

    lines = [PROJECT_TITLE, "=" * len(PROJECT_TITLE), "", "Study-hour descriptive statistics:", format_summary(study_summary), "",
             "Study hours vs. student marks (paired observations):",
             "  " + "; ".join(f"({hours:g} hours, {marks:g} marks)" for hours, marks in zip(study_hours, quiz_marks)),
             f"  Dot product: {dot_product:.6f}",
             f"  Sample covariance: {covariance_matrix[0, 1]:.6f}",
             f"  Correlation: {correlation_matrix[0, 1]:.6f}",
             "Sample covariance matrix (rows/columns: study hours, student marks):",
             np.array2string(covariance_matrix, precision=6),
             "Correlation matrix (rows/columns: study hours, student marks):",
             np.array2string(correlation_matrix, precision=6), "",
             "Gradient descent for quiz-mark prediction (1000 iterations):",
             "Features were standardized; quiz marks remain in their original units."]
    for learning_rate in learning_rates:
        slope, intercept, final_loss = model_results[learning_rate]
        lines.append(f"  Learning rate {learning_rate}: final MSE = {final_loss:.6f}; slope = {slope:.6f}; intercept = {intercept:.6f}")
    lines += ["", "Outlier experiment (last study-hour value changed from 5 to 25):",
              "  Before:", format_summary(study_summary), "  After:", format_summary(outlier_summary), "",
              "Constant-vector experiment (population statistics):",
              f"  Values: {constant_values.tolist()}",
              f"  Variance: {constant_variance:.6f}",
              f"  Standard deviation: {constant_standard_deviation:.6f}",
              f"  Correlation with quiz marks: {'undefined (zero standard deviation)' if constant_correlation is None else f'{constant_correlation:.6f}'}", ""]
    output_text = "\n".join(lines)
    results_path = OUTPUT_FOLDER / "study_statistics.txt"
    results_path.write_text(output_text, encoding="utf-8")
    print(output_text)

    plt.figure(figsize=(9, 5.5))
    for learning_rate in learning_rates:
        plt.plot(range(1, 1001), histories[learning_rate], label=f"Learning rate = {learning_rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error")
    plt.title("Gradient Descent: Loss by Iteration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "gradient_descent_loss.png", dpi=160)
    plt.close()

    # Show only the observed study-hour and student-mark pairs.
    plt.figure(figsize=(8, 5.5))
    plt.scatter(study_hours, quiz_marks, color="#3157a4", label="Observed pairs")
    plt.xlabel("Study hours per day")
    plt.ylabel("Quiz marks")
    plt.title("Study Hours vs. Student Marks")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "study_hours_vs_student_marks.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
