# Iris classification

The notebook explores petal and sepal features with logistic regression and random forests. Its random split varies from run to run. Use the separate five-nearest-neighbor baseline for a repeatable check.

## Run the baseline

```sh
python -m venv .venv
# Activate the environment first
python -m pip install scikit-learn
python evaluate.py
```

The evaluator reads iris.csv from the installed package and uses the Python standard library for prediction. Each class contributes 40 training and 10 test rows after shuffling with seed 42. Scaling uses training statistics only. The local run classified 30 of 30 test rows correctly. One small holdout is insufficient to compare models or estimate performance on new populations.

## Notebook

Install jupyterlab, pandas, matplotlib, numpy and seaborn alongside scikit-learn. Run `python -m jupyterlab classic-iris-dataset.ipynb`, restart the kernel and run cells in order. Compare confusion matrices across repeated splits before selecting a model.

## Repeated evaluation

Run `python compare.py` in the baseline environment. Each classifier uses the same five repeats of stratified five-fold cross-validation. Standardization is fitted within each training fold. The printed standard deviations describe dispersion across correlated folds and should not be read as confidence intervals. Rows are split by index, so identical measurements may occur on both sides.
