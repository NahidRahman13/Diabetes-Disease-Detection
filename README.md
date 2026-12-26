# Diabetes Disease Detection

Predicts whether a person has diabetes from basic health data. The notebook compares three machine learning models on 100,000 records: Logistic Regression, Decision Tree and Random Forest.

## Results

Tested on 30,000 records that were held out from training:

| Model | Accuracy | Precision | Recall | F1 score |
|---|---|---|---|---|
| Logistic Regression | 95.88% | 0.87 | 0.61 | 0.71 |
| Decision Tree | 95.37% | 0.73 | 0.73 | 0.73 |
| **Random Forest** | **96.93%** | **0.94** | **0.69** | **0.79** |

Precision, recall and F1 score are for the diabetes class.

Random Forest has the best accuracy and F1 score. Its confusion matrix:

| | Predicted: no diabetes | Predicted: diabetes |
|---|---|---|
| **Actual: no diabetes** | 27,333 | 120 |
| **Actual: diabetes** | 801 | 1,746 |

### Why accuracy is not enough

Only 8.5% of the people in the dataset have diabetes. A model that always answers "no diabetes" would already be about 91.5% accurate. Recall shows more: Random Forest finds 69% of the people with diabetes and misses 31%.

## Dataset

`dataset.csv` has 100,000 rows and no missing values.

| Column | Meaning |
|---|---|
| `gender` | Female, Male or Other |
| `age` | Age in years |
| `hypertension` | 1 if the person has high blood pressure |
| `heart_disease` | 1 if the person has heart disease |
| `smoking_history` | never, former, current, not current, ever or No Info |
| `bmi` | Body mass index |
| `HbA1c_level` | Average blood sugar over the past 2 to 3 months |
| `blood_glucose_level` | Blood glucose at the time of the test |
| `diabetes` | Target: 1 if the person has diabetes |

## Method

1. Explore the data with histograms, box plots and a correlation heatmap
2. Turn text columns into numbers and drop `gender`
3. Scale all features to the range 0 to 1
4. Split the data: 70% for training, 30% for testing
5. Train the three models and compare them

## Run it

You need Python 3.

```
git clone https://github.com/NahidRahman13/Diabetes-Disease-Detection.git
cd Diabetes-Disease-Detection
pip install notebook numpy pandas seaborn matplotlib scikit-learn
jupyter notebook diabetes-disease-detection.ipynb
```

The notebook was written in Google Colab. To run it on your computer, skip the cell that mounts Google Drive and load the data with:

```python
data1 = pd.read_csv("dataset.csv")
```

## Limitations and next steps

- Raise recall by lowering the decision threshold or using class weights
- Remove the 3,854 duplicate rows before splitting
- Use one-hot encoding for `smoking_history`, because its values have no order
- Limit the depth of the tree models, which overfit the training data

This is a learning project. It is not a medical tool and must not be used for diagnosis.


 
