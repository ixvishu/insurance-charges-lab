# Predicting medical insurance charges

[Live predictor](https://insurance-charges-lab.vercel.app/) · [Interactive ML walkthrough](https://insurance-charges-lab.vercel.app/working/) · [Python notebook](Insurance_Charges.ipynb) · [Study guide](docs/Study_Guide.pdf)

Can six features help estimate a medical charge more closely than guessing the same amount for everyone? This classroom project compares a median baseline, linear regression, a decision tree and a random forest. The target is the medical charge billed to insurance, in US dollars. A premium is the price of insurance coverage, a separate quantity.

## Try one example

1. Open the [predictor](https://insurance-charges-lab.vercel.app/) and reveal the recorded charge. The model estimates **$10,380.24** for the first test case. The recorded charge is **$8,688.86**.
2. Select **See this prediction step by step**. Follow the eight encoded values through the linear calculation, the decision tree and the average of 100 trees.
3. Change the age from 49 to 30. The estimate becomes **$5,231.31**. The edited example has no recorded charge. Restore the original to check the error.
4. In **Test errors**, inspect the largest miss. The forest has an average absolute error of **$2,384.09**, but it misses by more than $10,000 on 17 of the 268 test rows.

![Test predictions against recorded charges and the distribution of absolute errors](results/test_errors.png)

## Explore the project

| File | Purpose |
| --- | --- |
| [Study guide](docs/Study_Guide.pdf) | A two-minute presentation script, worked calculations and ten oral-exam questions |
| [PowerPoint](docs/Presentation.pptx) and [PDF slides](docs/Presentation.pdf) | Classroom presentation with speaker notes in the PowerPoint file |
| [Notebook](Insurance_Charges.ipynb) and [Python script](train.py) | Run the entire experiment with [insurance.csv](insurance.csv) |
| [Predictor](public/index.html) and [walkthrough](public/working/index.html) | The two pages of the static website |
| [Calculation code](public/working/math.js) | Encoding, least squares, split search, tree growth, inference and evaluation |
| [Model scores](results/model_scores.csv) and [test predictions](results/test_predictions.csv) | Check model performance and individual errors |

## Run the website locally

From the repository root, run the following command with Python 3.

```sh
python -m http.server 3000 --bind 127.0.0.1 --directory public
```

Open [the predictor](http://127.0.0.1:3000/) or [the walkthrough](http://127.0.0.1:3000/working/). There is no build step. The browser runs the calculations locally. Vercel serves the `public/` folder using [vercel.json](vercel.json).

The website includes [model parameters](public/model.js) and [teaching data](public/lab-data.js) from the Python experiment. The walkthrough computes the least-squares coefficients, can grow a new decision tree and checks the fitted forest against the original bootstrap draws. It calculates validation scores from the saved out-of-fold predictions. Editing a profile changes the example prediction, while the reported test scores refer to the fixed 268 examples.

## Run in Google Colab

- Download and extract the repository ZIP. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select **Insurance_Charges.ipynb**.
- In the left Files panel, upload **insurance.csv** from the same folder. Use this exact filename. A new Colab session may require a new CSV upload.
- Choose **Runtime → Run all**. The standard Colab Python environment includes the main libraries. Slightly different library versions may produce different numbers.
- In step 10, change one value in the example and rerun that cell. Use fictional inputs only.

## Run the Python experiment locally

Use Python 3.12 for the tested package versions. Open a terminal in the repository root beside this README. A virtual environment keeps these libraries separate from your other projects.

On macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

On Windows PowerShell, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

To use the notebook locally, install JupyterLab in the same environment with `python -m pip install jupyterlab` and launch `python -m jupyterlab`. On Windows use `.\.venv\Scripts\python.exe` in place of `python`. Open the notebook and select **Run All Cells**.

## What happens during training?

- Read the CSV, check for missing values and keep one copy of each exact row.
- Split 1,337 rows into 1,069 training rows and 268 test rows with random seed 42. Only the training rows inform the choice of model.
- Explore training patterns and encode sex, smoking status and region as binary indicator columns. The pipeline fits this transformation inside each fold.
- Compare the same five validation folds using mean absolute error (MAE). Select the lowest average validation MAE. Fit each model on the full training partition for comparison and evaluate on the held-out test rows.
- Verify the 100-tree average, inspect large misses and predict a fictional example.

| Method | Mean validation MAE | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Median baseline | $8,118.12 | $9,293.84 | $14,442.13 | −0.135 |
| Linear regression | $4,221.96 | $4,177.05 | $5,956.34 | 0.807 |
| Decision tree | $2,916.59 | $2,755.27 | $4,435.20 | 0.893 |
| Random forest | $2,546.29 | $2,384.09 | $4,247.19 | 0.902 |

The random forest had the lowest validation MAE. On the test rows its MAE was 74.3% below that of the median baseline. The first test case had a predicted charge of $10,380.24, a recorded charge of $8,688.86 and an absolute error of $1,691.38.

## Check the evidence

- **results/model_scores.csv** holds the unrounded comparison for all four methods.
- **results/test_predictions.csv** gives each test row, prediction, signed residual and absolute error. The index is the original zero-based data row, excluding the header. The website shows the corresponding one-based row number. Average the absolute error column to reproduce test MAE.
- **results/training_patterns.png** and **results/test_errors.png** show training patterns and evaluation errors.
- Running the notebook writes both CSV results. Running the script updates both CSV files and both images. The presentation, guide and website are snapshots of the original run. Rerunning the Python experiment does not overwrite the website’s saved model or data.

## Data and limitations

[insurance.csv](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv) comes from the public dataset collection accompanying Brett Lantz’s *Machine Learning with R*, chapter 6. This project includes the source CSV with all 1,338 rows. Its SHA-256 digest is `505c1cbc2e63d0363bac59501563df2530aadf4cdb9cfee226f4ef32f5468281`.

This small teaching dataset lacks dates and a verified sampling frame. Seventeen test predictions missed by more than $10,000. Associations in these data do not establish cause. Use fictional inputs for practice. Keep the exercise separate from real pricing, medical advice and insurance eligibility decisions.

For background, see the scikit-learn guides to [regression trees](https://scikit-learn.org/stable/modules/tree.html#regression), [random forests](https://scikit-learn.org/stable/modules/ensemble.html#forest), [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics).
