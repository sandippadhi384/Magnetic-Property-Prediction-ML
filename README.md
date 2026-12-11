# Machine Learning for Magnetic Property Prediction

This repository contains Python codes for the prediction of Curie temperature ($T\_C$), Néel temperature ($T\_N$), and ferromagnetic (FM) or antiferromagnetic (AFM) ordering from chemical compositions.

The codes accompany the manuscript by S. K. Padhi, S. K. Sahu, R. R. Mohapatra, and P. Padhan, *An Interpretable Machine-Learning Framework for Predicting Magnetic Transition Temperature and Magnetic Ordering in Chemically Diverse Materials*, submitted to *Physical Chemistry Chemical Physics*.

The workflow combines composition-based descriptors, model-based statistical feature selection (MBSFS), Extra Trees, PCA–K-means clustering, and SHAP analysis.

## Requirements

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

The notebooks can be run using Jupyter or Google Colab. Use the package versions compatible with the saved models; see `requirements.txt`. Restart the notebook kernel after installing packages.

## Prediction of Magnetic Properties

Run [Predict\_Magnetic\_Properties.ipynb](Predict_Magnetic_Properties.ipynb) to predict magnetic properties for one or more chemical compositions without retraining the models.

**Input:** Chemical formulas, for example:

```python
formulas = \['Fe0.8Cu0.2Cr2S4', 'La0.7Sr0.3MnO3']
TASK = 'auto'
```

|Task|Output|
|-|-|
|`TC`|Curie temperature (K)|
|`TN`|Néel temperature (K)|
|`classification`|FM or AFM ordering and FM probability|
|`both`|Both conditional temperatures and magnetic ordering|
|`auto`|Predicted magnetic ordering and corresponding transition temperature (K)|

The three fitted models must be placed in `Training global models/`:

* `curie\_regressor.joblib`
* `neel\_regressor.joblib`
* `magnetic\_state\_classifier.joblib`

Obtain the compatible model files from the associated author-provided release. Only load trusted joblib files. Predictions are saved in `Prediction\_results/Predicted\_Magnetic\_Properties.csv`.

The classifier distinguishes FM from AFM within the scope of the training data; it does not determine whether an arbitrary composition is magnetic. Temperature predictions are composition-based and may not capture structural or processing effects.

## Codes Overview

### Feature Engineering

* [Data\_Preparation.ipynb](Feature_Engineering/Data_Preparation.ipynb): prepares the curated input datasets, generates composition-based descriptors, and removes redundant and constant descriptors.
* [Feature\_Extraction.ipynb](Feature_Engineering/Feature_Extraction.ipynb): defines the elemental statistical descriptors, spin-only magnetic moment, Magpie, Deml, elemental fraction, and stoichiometric features.
* [Feature\_Extraction.py](Feature_Extraction.py): reusable descriptor-generation functions.
* [Prediction\_Functions.py](Prediction_Functions.py): loads fitted models, selects features in the training order, applies fitted preprocessing, and predicts magnetic properties.

### Model Training

|Notebook|Description|
|-|-|
|[TC\_Regression.ipynb](Model_Training/TC_Regression.ipynb)|Curie temperature regression, model comparison, five-fold cross-validation, and MBSFS using MAE.|
|[TN\_Regression.ipynb](Model_Training/TN_Regression.ipynb)|Néel temperature regression, model comparison, five-fold cross-validation, and MBSFS using MAE.|
|[FM\_AFM\_Classification.ipynb](Model_Training/FM_AFM_Classification.ipynb)|Magnetic ordering classification with ten-fold stratified cross-validation and ROC–AUC-based feature selection.|
|[MBSFS.ipynb](Model_Training/MBSFS.ipynb)|Generalized feature ranking and progressive feature addition for regression and classification.|
|[PCA\_KMeans\_Clustering.ipynb](Model_Training/PCA_KMeans_Clustering.ipynb)|PCA, K-means clustering, elbow analysis, t-SNE, and elemental occurrence distributions.|
|[Cluster\_Specific\_Regression.ipynb](Model_Training/Cluster_Specific_Regression.ipynb)|Cluster-specific Extra Trees regression with ten-fold cross-validation and MBSFS.|

### Interpretability and Validation

* [SHAP\_Analysis.ipynb](Interpretability_and_Validation/SHAP_Analysis.ipynb): SHAP summary, dependence, and individual-compound waterfall plots for global and cluster-specific models. Select the model and composition in the notebook.
* [External\_Validation.ipynb](Interpretability_and_Validation/External_Validation.ipynb): compares experimental and predicted magnetic properties and calculates evaluation metrics. It also supports optional cluster-specific predictions and doping-series plots.

## Datasets

The full-feature and MBSFS-selected datasets are stored separately under `Extracted\_features/`. Obtain the required data files from the associated author-provided release before running the training notebooks.

|Dataset|Full-feature input filename|
|-|-|
|Curie temperature|`TC\_dataset.pkl`|
|Néel temperature|`TN\_dataset.pkl`|
|FM–AFM classification|`Classification\_dataset.pkl`|

Place these files in `Extracted\_features/Original\_features/`. To regenerate the descriptors from curated CSV files, use `Data\_Preparation.ipynb` and set its `DATA\_DIR` to the directory containing those files. Copy the resulting PKL files to `Original\_features/`.

Before running a training notebook, set `MAGNETIC\_DATA\_DIR` to the absolute path of `Original\_features/`. For example, execute the following from the repository root:

```python
import os
from pathlib import Path

os.environ\['MAGNETIC\_DATA\_DIR'] = str(
    Path.cwd() / 'Extracted\_features' / 'Original\_features'
)
```

The training notebooks save the fitted models, cross-validation results, selected descriptor names, MBSFS datasets, and test predictions in their respective output folders.

Run `PCA\_KMeans\_Clustering.ipynb` before `Cluster\_Specific\_Regression.ipynb`. Both use the same `Cluster\_MBSFS\_CV\_results/` directory and the same fitted clustering objects. Cluster-specific models are generated by the training notebooks and are not required for global predictions.

For cluster-dependent SHAP or validation, set `CLUSTER\_DIR` to that results directory. The MBSFS-selected PKL files can be copied into `Extracted\_features/MBSFS\_features/` for convenient distribution.

### Example Data

* [Validation.csv](Example_Data/Validation.csv): chemical compositions and experimental Curie temperatures for the literature comparison.
* [Doping\_Validation\_Template.csv](Example_Data/Doping_Validation_Template.csv): input format for experimental doping concentration, transition temperature, and magnetic ordering. Populate it with verified experimental data before use.

## Manuscript Analyses

|Analysis|Corresponding code|
|-|-|
|Table 1; Figures 2–3|`TC\_Regression.ipynb`, `TN\_Regression.ipynb`, `SHAP\_Analysis.ipynb`|
|Figure 4|`PCA\_KMeans\_Clustering.ipynb`|
|Table 2; Table S3; Figure S4|`Cluster\_Specific\_Regression.ipynb`|
|Figures 5–7|`SHAP\_Analysis.ipynb` (select cluster, descriptors, or compound)|
|Table 3|`External\_Validation.ipynb`|
|Table 4; Figure 8|`FM\_AFM\_Classification.ipynb`, `SHAP\_Analysis.ipynb`|
|Figures S5–S6|`External\_Validation.ipynb` with experimental doping-series data|

The notebooks generate the numerical results and individual analysis plots; the exact manuscript layouts may require additional plotting. Reproduction of reported metrics requires the corresponding data, trained models, settings, and software environment.

## Citation

Please cite the accompanying manuscript when using these codes. See [CITATION.cff](CITATION.cff) for citation information.

