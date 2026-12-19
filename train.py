"""Run from the project directory with python train.py. See the notebook for explanations."""
import matplotlib
matplotlib.use("Agg")  # The command-line version saves charts to disk.
from pathlib import Path
Path("results").mkdir(exist_ok=True)


# Predicting medical insurance charges

# 1 · Read the data and define the problem
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

raw = pd.read_csv("insurance.csv")
print("Rows and columns:", raw.shape)
print("Missing values:", raw.isna().sum().sum())
print("Exact repeats after the first copy:", raw.duplicated().sum())
print(raw.head(3).to_string(index=False))


# 2 · Clean the rows and hide the test answers
df = raw.drop_duplicates()
X = df.drop(columns="charges")
y = df["charges"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
assert X_train.index.intersection(X_test.index).empty
assert "charges" not in X_train
print(f"{len(df):,} unique rows = {len(X_train):,} training + {len(X_test)} test")


# 3 · Look for patterns in the training data
train = X_train.assign(charges=y_train)
print(train.groupby("smoker").charges.agg(["count", "mean", "median"]).round(2))
print("\nMean charges in dollars by group")
print(train.groupby(["smoker", np.where(train.bmi < 30, "BMI < 30", "BMI >= 30")])
      .charges.mean().unstack().round(2))

teal, orange, ink = "#087d75", "#c35629", "#18344a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": ink, "axes.titlecolor": ink, "figure.dpi": 112})
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, feature, label in zip(axes, ["age", "bmi"], ["Age (years)", "Body mass index"]):
    for group, color in [("no", teal), ("yes", orange)]:
        rows = train[train.smoker == group]
        ax.scatter(rows[feature], rows.charges, label="Smoker = " + group,
                   color=color, s=14, alpha=0.62, linewidths=0)
    ax.set_xlabel(label)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.grid(axis="y", alpha=0.15)
axes[0].set_ylabel("Recorded charge")
axes[0].legend(frameon=False, loc="upper left")
axes[1].axvline(30, linestyle="--", color=ink, alpha=0.6)
fig.savefig("results/training_patterns.png", dpi=165)
plt.close(fig)

def pipeline(model):
    encode = ColumnTransformer([
        ("numbers", "passthrough", ["age", "bmi", "children"]),
        ("categories", OneHotEncoder(drop="first", sparse_output=False),
         ["sex", "smoker", "region"])
    ], verbose_feature_names_out=False)
    return make_pipeline(encode, model)


# 5 · Define a fair comparison
models = {
    "Median baseline": pipeline(DummyRegressor(strategy="median")),
    "Linear regression": pipeline(LinearRegression()),
    "Decision tree": pipeline(DecisionTreeRegressor(
        max_depth=3, min_samples_leaf=10, random_state=42)),
    "Random forest": pipeline(RandomForestRegressor(
        n_estimators=100, max_depth=6, min_samples_leaf=5,
        max_features=7, random_state=42))
}


# 6 · Choose the model using training data only
folds = KFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    errors = -cross_val_score(model, X_train, y_train, cv=folds,
                              scoring="neg_mean_absolute_error")
    scores[name] = errors.mean()
winner = min(scores, key=scores.get)
for name, score in scores.items():
    print(f"{name:20}  ${score:,.2f}")
print("Lowest average validation MAE:", winner)

for model in models.values():
    model.fit(X_train, y_train)
best = models[winner]
pred = best.predict(X_test)
case = X_test.iloc[[0]]
print(case.to_string(index=False))
print("\nEncoded values")
names = best[0].get_feature_names_out()
encoded = best[0].transform(case)
print(pd.Series(encoded[0], index=names).to_string())
for name, model in models.items():
    print(f"{name:20}  ${model.predict(case)[0]:,.2f}")


# What the linear model adds up
linear = models["Linear regression"][-1]  # Last step of the pipeline
contributions = pd.DataFrame({
    "input": encoded[0], "weight": linear.coef_,
    "contribution": encoded[0] * linear.coef_
}, index=names)
print(contributions.round(3))
print(f"Intercept: ${linear.intercept_:,.2f}")
print(f"Total: ${linear.intercept_ + contributions.contribution.sum():,.2f}")


# What the decision tree asks
tree = models["Decision tree"][-1]
print(export_text(tree, feature_names=list(names)))
leaf = tree.apply(encoded)[0]
print("Training rows in this leaf:", tree.tree_.n_node_samples[leaf])
print(f"Leaf mean: ${tree.predict(encoded)[0]:,.2f}")


# How the random forest combines 100 answers
forest = models["Random forest"][-1]
votes = [tree.predict(encoded)[0] for tree in forest.estimators_]
print("First three estimates:", [f"${v:,.2f}" for v in votes[:3]])
print(f"Sum of {len(votes)} estimates: ${sum(votes):,.2f}")
print(f"Mean: ${np.mean(votes):,.2f}")
assert np.isclose(np.mean(votes), models["Random forest"].predict(case)[0])


# 8 · Reveal the answers and measure the errors
err = abs(y_test - pred)
print(f"First estimate: ${pred[0]:,.2f}   Recorded: ${y_test.iloc[0]:,.2f}")
print(f"Absolute error: ${err.iloc[0]:,.2f}\n")
report = []
for name, model in models.items():
    estimates = model.predict(X_test)
    report.append({
        "model": name, "validation_MAE": scores[name],
        "test_MAE": mean_absolute_error(y_test, estimates),
        "test_RMSE": np.sqrt(mean_squared_error(y_test, estimates)),
        "test_R2": r2_score(y_test, estimates)
    })
results = pd.DataFrame(report).set_index("model")
print(results.round(3).to_string())
baseline_error = results.loc["Median baseline", "test_MAE"]
print(f"Test MAE reduction vs baseline: {1 - err.mean()/baseline_error:.1%}")

audit = X_test.assign(actual=y_test, predicted=pred, residual=y_test-pred, absolute_error=err)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
limit = max(y_test.max(), pred.max()) * 1.05
axes[0].plot([0, limit], [0, limit], "--", color=ink, label="Perfect prediction")
axes[0].scatter(y_test, pred, s=20, c=np.where(err > 10000, orange, teal), alpha=0.75)
axes[0].set(xlabel="Recorded charge (USD)", ylabel="Predicted charge (USD)",
            xlim=(0, limit), ylim=(0, limit), title="268 test records")
axes[0].legend(frameon=False)
axes[1].hist(err, bins=np.arange(0, max(err)+1000, 1000), color=teal, edgecolor="white")
axes[1].axvline(err.mean(), color=orange, linewidth=2, label=f"MAE ${err.mean():,.0f}")
axes[1].set(xlabel="Absolute error (USD)", ylabel="Number of records", title="How far off were we?")
axes[1].legend(frameon=False)
fig.savefig("results/test_errors.png", dpi=165)
plt.close(fig)
print(f"Orange points on the left: {(err > 10000).sum()} errors over $10,000")
print(f"Median error magnitude: ${err.median():,.2f}   Largest: ${err.max():,.2f}")
print(audit.groupby("smoker").absolute_error.agg(["count", "mean"]).round(2))
print(audit.nlargest(3, "absolute_error")[["actual", "predicted", "residual"]].round(2))

profile = pd.DataFrame([{
    "age": 49, "sex": "male", "bmi": 22.515, "children": 0,
    "smoker": "no", "region": "northeast"
}])
# Keep the classroom demo within the ranges and categories seen during training.
for field in ["age", "bmi", "children"]:
    low, high = X_train[field].min(), X_train[field].max()
    value = profile.at[0, field]
    if not low <= value <= high or (field != "bmi" and not float(value).is_integer()):
        raise ValueError(f"Check {field}. Use {low} to {high} and whole years or children.")
for field in ["sex", "smoker", "region"]:
    if profile.at[0, field] not in X_train[field].unique():
        raise ValueError(f"Choose {field} from {sorted(X_train[field].unique())}")
print(profile.to_string(index=False))
print(f"{winner} estimate: ${best.predict(profile)[0]:,.2f}")


# 11 · Save the evidence and summarize
from pathlib import Path
Path("results").mkdir(exist_ok=True)
results.to_csv("results/model_scores.csv")
audit.to_csv("results/test_predictions.csv", index_label="original_row_index")
print("Saved model comparisons and", len(audit), "test predictions.")
