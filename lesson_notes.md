# Hands-On Code Walkthrough — supplied lesson material

This folder contains runnable reproductions of the examples and guided practices from the supplied lesson text. The lesson's generic note about reusing a Week 9 folder for Week 10 does not rename this submission: the project root remains the Week 2 project directory requested for this assignment.

## Practical study workflow: from reading to execution

Keep the week's work in one directory and keep a separate copy of the original input or dataset. A directory is a folder; the terminal's current working directory controls how relative file paths resolve. Before running a script, navigate to the project root, activate the intended virtual environment, and use that same Python interpreter to install dependencies and run the code. Check the selected interpreter with:

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
```

Create and activate a virtual environment from the project root (Python 3.11 is a reasonable starting point, subject to package compatibility):

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the scripts from the project root:

```bash
python main.py
python walkthrough_reproduction/walkthrough.py
python walkthrough_reproduction/statistics_workshop.py
python walkthrough_reproduction/learn_one_weight.py
python walkthrough_reproduction/guided_practice.py
```

The commands belong in a terminal, not in a `.py` source file. Source files contain Python only. Read the real result files under `outputs/`; plots are saved as PNG files rather than relying on a graphical window. If package installation fails, consult the official Python, NumPy, or Matplotlib installation guidance for the operating system and Python version in use. No external dataset is downloaded: the lesson's toy inputs are written directly in the examples, while the requested Week 2 values are in `main.py`.

## Execution checkpoints

- `np.array(...)` constructs an array with a numeric or inferred dtype and a shape. Check both before an operation, especially when a feature vector is expected to be two-dimensional.
- NumPy's `var` defaults to population variance, dividing by `n`. `var(ddof=1)` uses the sample convention, dividing by `n - 1`. State which convention is used when reporting variance.

## Additional workshop: numerical reasoning with NumPy

The workshop uses five small paired observations so calculations can be checked independently. The source is [`statistics_workshop.py`](statistics_workshop.py), and its actual run is saved in [`../outputs/statistics_workshop_results.txt`](../outputs/statistics_workshop_results.txt).

Inputs:

```python
hours = np.array([1, 2, 3, 4, 5], dtype=float)
scores = np.array([40, 52, 63, 72, 88], dtype=float)
```

The hours have mean 3 and median 3. Their deviations from the mean are -2, -1, 0, 1, and 2; their squared deviations sum to 10. Dividing by five gives population variance 2; dividing by four gives sample variance 2.5. The corresponding standard deviations are the square roots: approximately 1.414214 and 1.581139. The program also computes population covariance and Pearson correlation for the paired observations. Both arrays generally increase together, so the measured linear association is positive; correlation does not establish causation.

The outlier variant replaces the final hour value with 25. The new sum is 35 and the mean is 7, while the median remains 3. The population variance becomes 82. An extreme value can be a genuine measurement or a data-entry error; investigate it rather than automatically deleting it. Twenty-five hours cannot represent one day's elapsed study time under a daily-hours definition, but could be plausible if the unit were weekly hours. Interpretation depends on the data definition.

## From slope to a learned coefficient

[`learn_one_weight.py`](learn_one_weight.py) fits the tiny dataset `x = [1, 2, 3]`, `y = [2, 4, 6]` with one coefficient `w`, initialized to zero. The model predicts `w * x`, and mean squared error is:

```text
L(w) = (1/n) * sum((w*x_i - y_i)^2)
```

Differentiating with respect to `w` gives:

```text
dL/dw = (2/n) * sum(x_i * (w*x_i - y_i))
```

At the start, predictions are zero and residuals are `[-2, -4, -6]`. Multiplying each residual by its input gives `[-2, -8, -18]`, whose mean is `-28/3`; doubling gives gradient `-56/3` (about `-18.667`). With rate 0.05, the first update makes `w` about 0.9333, moving predictions toward the targets. Each next update uses the newly updated coefficient.

The script records 12-step loss histories for rates 0.01, 0.05, and 0.3 in [`../outputs/one_weight_results.txt`](../outputs/one_weight_results.txt), and plots them in [`../outputs/one_weight_loss_histories.png`](../outputs/one_weight_loss_histories.png). In the actual run, rate 0.05 approaches the exact coefficient 2; rate 0.01 moves more slowly; rate 0.3 becomes unstable and the loss grows. In a multiple-feature version, the parameter and gradient become vectors, with a partial derivative for each coefficient.

## Guided practices 2.1–2.8

All eight examples are calculated by [`guided_practice.py`](guided_practice.py). Actual outputs are saved in [`../outputs/guided_practice_results.txt`](../outputs/guided_practice_results.txt).

### 2.1 Compute a weighted score

- **Input:** `x = [2, 5, 1]`, `w = [3, 0.5, -2]`, bias `b = 4`.
- **Procedure:** Multiply matching entries, sum, and add bias.
- **Result:** `6 + 2.5 - 2 + 4 = 10.5`.
- **Why:** A dot product maps a feature vector to one number; bias shifts the result.
- **Change:** Change the third feature to 3. The result is 6.5, lower by 4 because its weight is -2.

### 2.2 Check a matrix product

- **Input:** `A = [[1, 2], [0, 3]]`, `B = [[4, 1], [2, 5]]`.
- **Procedure:** Calculate each row-column dot product.
- **Results:** `AB = [[8, 11], [6, 15]]`; `BA = [[4, 11], [2, 19]]`.
- **Why:** Matrix multiplication is ordered and requires matching inner dimensions. The different results show it is not generally commutative.

### 2.3 Conditional probability from a table

- **Input:** 80 requests; 20 are mobile; 8 are both mobile and failed.
- **Procedure:** Divide the joint count by the total for the joint probability, and divide by the mobile count for failure given mobile.
- **Results:** `P(mobile and failed) = 8/80 = 0.1`; `P(failed | mobile) = 8/20 = 0.4`.
- **Why:** The denominator identifies the population considered.
- **Change:** Add 12 mobile successes. Then 8 of 32 mobile requests failed, so the conditional probability is `8/32 = 0.25`.

### 2.4 Sampling and inference

- **Input:** Response times 100, 110, 120, 130, and 140 ms, all measured at noon.
- **Procedure:** Compute the sample mean and state the population the sample can describe.
- **Result:** Mean is 120 ms for these measured requests. This noon-only sample does not establish all-day latency.
- **Why:** A single time window can omit peak traffic periods.
- **Change:** Add one peak-hour observation of 300 ms. The new mean is 150 ms; changing the sampling mix changes the descriptive result.

### 2.5 Measure spread by hand

- **Input:** `[3, 3, 9, 9]`.
- **Procedure:** Find the mean and squared deviations, then divide by `n` and `n-1` separately.
- **Results:** Mean 6; population variance 9; sample variance 12; population SD 3.
- **Why:** The variance convention changes the denominator, so report it.
- **Change:** Add 10 to every value. The mean becomes 16 and variance remains 9.

### 2.6 Recognize nonlinear association

- **Input:** `x = [-2, -1, 0, 1, 2]`, `y = [4, 1, 0, 1, 4]`.
- **Procedure:** Inspect the paired pattern and compute Pearson correlation.
- **Result:** Correlation is 0 by symmetry, although `y = x^2` is a deterministic nonlinear relationship.
- **Why:** Pearson correlation measures linear association and can miss nonlinear patterns.
- **Change:** Replace `y` with `3x`; correlation is 1 because the relation is positive and linear.

### 2.7 Approximate a derivative

- **Input:** `f(w) = w^3`, evaluated at 2, increment 0.01.
- **Procedure:** Compare `(f(2.01) - f(2))/0.01` with the exact derivative `3w^2`.
- **Result:** Finite difference 12.0601; exact derivative 12.
- **Why:** A small finite difference approximates local slope but is not exact.
- **Change:** Increment 0.1 gives 12.61, farther from 12.

### 2.8 Track loss across updates

- **Input:** `L(w) = w^2`, start `w = 8`, rate 0.25.
- **Procedure:** Recompute gradient `2w` and perform three updates.
- **Result:** Weights 4, 2, 1; losses 16, 4, 1.
- **Why:** The gradient is recomputed at each step; this rate halves the parameter each update.
- **Change:** Rate 1.0 alternates between -8 and 8; loss stays 64.
