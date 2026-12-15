# Machine Learning for Magnetic Property Prediction
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25099314.svg)](https://doi.org/10.5281/zenodo.25099314)
## Online Magnetic Property Prediction

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://magnetic-property-predictor.streamlit.app)

A publicly accessible web-based machine-learning interface is available for predicting Curie temperature, Néel temperature, and ferromagnetic/antiferromagnetic (FM–AFM) ordering directly from chemical compositions.

**Access the prediction tool:** https://magnetic-property-predictor.streamlit.app

The interface incorporates three pretrained global Extra Trees models using MBSFS-selected composition-based descriptors.

This repository contains Python codes for the prediction of Curie temperature ($T\_C$), Néel temperature ($T\_N$), and ferromagnetic (FM) or antiferromagnetic (AFM) ordering from chemical compositions.

The workflow combines composition-based descriptors, model-based statistical feature selection (MBSFS), Extra Trees, PCA–K-means clustering, and SHAP analysis.

## Requirements

Clone the GitHub repository:

```bash
git clone https://github.com/sandippadhi384/Magnetic-Property-Prediction-ML.git
cd Magnetic-Property-Prediction-ML
```

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

The notebooks can be run using Jupyter or Google Colab. For execution in Google Colab, clone the repository into the runtime and set the working directory to the repository root before importing the Python modules.

Use the package versions compatible with the saved models, as specified in `requirements.txt`. Restart the notebook kernel after installing packages if required.


The extracted feature datasets and pretrained machine learning models are available in the [GitHub Releases](https://github.com/sandippadhi384/Magnetic-Property-Prediction-ML/releases) section.

### Extracted Features

- `Original_features.zip`: Composition-based descriptors before MBSFS.
- `MBSFS_features.zip`: Selected descriptors after MBSFS.

### Trained Models

- `curie_regressor.joblib`: Curie temperature prediction.
- `neel_regressor.joblib`: Néel temperature prediction.
- `magnetic_state_classifier.joblib`: FM–AFM classification.

The datasets and trained models are distributed as release assets rather than being stored directly in the source-code repository.

After downloading the files, extract the datasets and organize them locally as follows:

```
Magnetic-Property-Prediction-ML/
├── Extracted_features/
│   ├── Original_features/
│   └── MBSFS_features/
└── Training global models/
    ├── curie_regressor.joblib
    ├── neel_regressor.joblib
    └── magnetic_state_classifier.joblib
```

Set the corresponding file paths in the notebooks before execution. Only the three pretrained models are required for direct global prediction; the extracted feature datasets are required for model training and dataset-based analyses.


## Prediction of Magnetic Properties

Run [Predict\_Magnetic\_Properties.ipynb](Predict_Magnetic_Properties.ipynb) to predict magnetic properties for one or more chemical compositions without retraining the models.

**Input:** Chemical formulas, for example:

```python
formulas = ['Fe0.8Cu0.2Cr2S4', 'La0.7Sr0.3MnO3']
TASK = 'auto'
```

|Task|Output|
|-|-|
|`TC`|Curie temperature (K)|
|`TN`|Néel temperature (K)|
|`classification`|FM or AFM ordering and FM probability|
|`both`|Both conditional temperatures and magnetic ordering|
|`auto`|Predicted magnetic ordering and corresponding transition temperature (K)|

Download the three fitted models from GitHub Releases and place them in the local Training global models/ directory:

* `curie\_regressor.joblib`
* `neel\_regressor.joblib`
* `magnetic\_state\_classifier.joblib`

Only load trusted joblib files. Predictions are saved in `Prediction\_results/Predicted\_Magnetic\_Properties.csv`.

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

The full-feature and MBSFS-selected datasets are available through [GitHub Releases](https://github.com/sandippadhi384/Magnetic-Property-Prediction-ML/releases). Download and extract the corresponding ZIP files into the local `Extracted_features/Original_features/` and `Extracted_features/MBSFS_features/` directories before running the relevant notebooks.


|Dataset|Full-feature input filename|
|-|-|
|Curie temperature|`TC_dataset.pkl`|
|Néel temperature|`TN_dataset.pkl`|
|FM–AFM classification|`Classification_dataset.pkl`|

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

For cluster-dependent SHAP or validation, set `CLUSTER\_DIR` to that results directory. The MBSFS-selected PKL files generated during model training can be saved separately in Extracted_features/MBSFS_features/ for subsequent analyses.

### Example Data

* [Validation.csv](Example_Data/Validation.csv): chemical compositions and experimental Curie temperatures for the literature comparison.
* [Doping\_Validation\_Template.csv](Example_Data/Doping_Validation_Template.csv): input format for experimental doping concentration, transition temperature, and magnetic ordering. Populate it with verified experimental data before use.
* [Global_TC_Validation_Predictions.csv](Example_Data/Global_TC_Validation_Predictions.csv): Experimental and predicted Curie temperatures for 49 literature-derived magnetic compositions using global Extra Trees regression models trained with full and MBSFS-selected descriptor sets. The dataset is provided to facilitate comparison of predictive performance with and without descriptor optimisation.


The notebooks generate the numerical results and individual analysis plots; the exact manuscript layouts may require additional plotting. Reproduction of reported metrics requires the corresponding data, trained models, settings, and software environment.

## Citation

If you use the codes, datasets, or pretrained models provided in this repository in your research, please cite the following associated research software and data archive:

S. K. Padhi, S. K. Sahu, R. R. Mohapatra, and P. Padhan, An Interpretable Machine-Learning Framework for Predicting Magnetic Transition Temperature and Magnetic Ordering in Chemically Diverse Materials: Codes, Datasets and Trained Models, Zenodo (2026).

DOI: [10.5281/zenodo.25099314](https://doi.org/10.5281/zenodo.25099314)



