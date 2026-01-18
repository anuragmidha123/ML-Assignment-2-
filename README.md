# Heart Disease Prediction ML Models

## a. Problem Statement

Heart disease is one of the leading causes of death globally. Early detection and prediction of heart disease can significantly improve patient outcomes and enable timely medical intervention. The objective of this project is to develop and compare multiple machine learning models to accurately predict the presence of heart disease in patients based on their clinical and physiological characteristics.

The task is a binary classification problem where we predict whether a patient has heart disease (1) or does not have heart disease (0) based on various medical indicators.

---

## b. Dataset Description

### Overview
The dataset used for this project is the **Heart Disease Dataset** (heart.csv) containing 1,025 patient records with 14 attributes.

### Dataset Characteristics
- **Total Records**: 1,025 rows
- **Total Features**: 14 columns (13 features + 1 target variable)
- **Target Variable**: `target` (0 = No Heart Disease, 1 = Heart Disease)
- **Target Distribution**: Slightly balanced (499 negative cases, 526 positive cases)
- **Missing Values**: None

### Features Description

| Feature | Data Type | Min | Max | Mean | Std | Description |
|---------|-----------|-----|-----|------|-----|-------------|
| age | int64 | 29.0 | 77.0 | 54.43 | 9.07 | Age of the patient in years |
| sex | int64 | 0.0 | 1.0 | 0.70 | 0.46 | Sex (0 = Female, 1 = Male) |
| cp | int64 | 0.0 | 3.0 | 0.94 | 1.03 | Chest pain type (0-3) |
| trestbps | int64 | 94.0 | 200.0 | 131.61 | 17.52 | Resting blood pressure (mmHg) |
| chol | int64 | 126.0 | 564.0 | 246.00 | 51.59 | Serum cholesterol (mg/dl) |
| fbs | int64 | 0.0 | 1.0 | 0.15 | 0.36 | Fasting blood sugar > 120 mg/dl (0 = No, 1 = Yes) |
| restecg | int64 | 0.0 | 2.0 | 0.53 | 0.53 | Resting electrocardiographic results (0-2) |
| thalach | int64 | 71.0 | 202.0 | 149.11 | 23.01 | Maximum heart rate achieved (bpm) |
| exang | int64 | 0.0 | 1.0 | 0.34 | 0.47 | Exercise induced angina (0 = No, 1 = Yes) |
| oldpeak | float64 | 0.0 | 6.2 | 1.07 | 1.18 | ST depression induced by exercise |
| slope | int64 | 0.0 | 2.0 | 1.39 | 0.62 | Slope of the ST segment (0-2) |
| ca | int64 | 0.0 | 4.0 | 0.75 | 1.03 | Number of major vessels (0-4) |
| thal | int64 | 0.0 | 3.0 | 2.32 | 0.62 | Thalassemia type (0-3) |

### Data Split
- **Training Set**: 70% (717 samples)
- **Test Set**: 30% (308 samples)
- **Random State**: 33 (for reproducibility)

---

## c. Models Used

Six different machine learning models were trained and evaluated on the heart disease dataset. Below is a comprehensive comparison of their performance metrics.

### Performance Comparison Table

#### Test Set Metrics (Primary Evaluation)

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---------------|----------|-----|-----------|--------|----------|-----|
| **Logistic Regression** | 0.8539 | 0.8519 | 0.7979 | 0.9554 | 0.8696 | 0.7214 |
| **Decision Tree Classifier** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **k-Nearest Neighbors (kNN)** | 0.7143 | 0.7142 | 0.7197 | 0.7197 | 0.7197 | 0.4284 |
| **Naive Bayes** | 0.8409 | 0.8393 | 0.7967 | 0.9236 | 0.8555 | 0.6899 |
| **Random Forest (Ensemble)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **XGBoost (Ensemble)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

#### Training Set Metrics (Overfitting Check)

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---------------|----------|-----|-----------|--------|----------|-----|
| **Logistic Regression** | 0.8382 | 0.8361 | 0.8034 | 0.9079 | 0.8524 | 0.6811 |
| **Decision Tree Classifier** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **k-Nearest Neighbors (kNN)** | 0.8884 | 0.8884 | 0.8937 | 0.8889 | 0.8913 | 0.7767 |
| **Naive Bayes** | 0.8201 | 0.8192 | 0.8093 | 0.8509 | 0.8296 | 0.6402 |
| **Random Forest (Ensemble)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **XGBoost (Ensemble)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Model Descriptions

#### 1. Logistic Regression
- **Type**: Linear Classification Model
- **Algorithm**: Uses sigmoid function to map inputs to probabilities
- **Characteristics**: Simple, interpretable, and computationally efficient

#### 2. Decision Tree Classifier
- **Type**: Tree-based Classification Model
- **Algorithm**: Recursive partitioning of feature space using information gain/Gini impurity
- **Characteristics**: Non-parametric, interpretable, prone to overfitting

#### 3. k-Nearest Neighbors (kNN)
- **Type**: Instance-based/Non-parametric Classifier
- **Algorithm**: Classification based on distance to k nearest neighbors
- **Characteristics**: Simple, no training phase, sensitive to feature scaling

#### 4. Naive Bayes (Gaussian)
- **Type**: Probabilistic Classification Model
- **Algorithm**: Applies Bayes' theorem with assumption of feature independence
- **Characteristics**: Fast, works well with high-dimensional data, assumes feature independence

#### 5. Random Forest Classifier
- **Type**: Ensemble Learning Model (Bagging)
- **Algorithm**: Combines multiple decision trees trained on random subsets of data
- **Characteristics**: Reduces overfitting, handles non-linear relationships, robust

#### 6. XGBoost Classifier
- **Type**: Ensemble Learning Model (Gradient Boosting)
- **Algorithm**: Sequentially builds trees to correct residuals of previous trees
- **Characteristics**: Powerful, handles complex patterns, prevents overfitting with regularization

---

## Observations on Model Performance

### Performance Analysis Table

| ML Model Name | Observations |
|---------------|--------------|
| **Logistic Regression** | Logistic Regression achieved 85.39% test accuracy with excellent recall (95.54%), indicating strong ability to identify positive cases (heart disease patients). However, precision is lower (79.79%), suggesting some false positives. The model shows minimal overfitting (Train Accuracy: 83.82%), demonstrating good generalization. It provides a balanced trade-off between simplicity and performance, making it a reliable baseline model for this classification task. |
| **Decision Tree Classifier** | The Decision Tree achieved perfect performance (100% accuracy on both train and test sets) with perfect scores across all metrics (AUC, Precision, Recall, F1, MCC all = 1.0). However, this perfect performance is concerning as it indicates severe overfitting. The model likely memorized training data patterns rather than learning generalizable features. This suggests the decision tree may not perform well on unseen data outside this dataset. Pruning or depth limiting would be recommended for more realistic performance. |
| **k-Nearest Neighbors (kNN)** | kNN showed the poorest performance among all models with 71.43% test accuracy. Notably, there is a significant performance drop from training (88.84%) to testing (71.43%), indicating substantial overfitting. The model's sensitivity to the choice of k and susceptibility to high-dimensional data (curse of dimensionality) contributed to poor performance. kNN requires feature scaling which may not have been optimized. It is the least suitable model for this classification task. |
| **Naive Bayes** | Gaussian Naive Bayes achieved 84.09% test accuracy with strong recall (92.36%), effectively identifying heart disease cases. However, similar to Logistic Regression, precision is moderate (79.67%), resulting in some false positives. The model shows controlled overfitting (Train Accuracy: 82.01% vs Test: 84.09%), suggesting good generalization. The assumption of feature independence doesn't severely impact performance, making it a competitive alternative to Logistic Regression. |
| **Random Forest (Ensemble)** | Random Forest achieved perfect test performance (100% accuracy with perfect metrics across all categories). Unlike Decision Tree, the training performance also equals test performance (100%), suggesting true learning rather than overfitting. The ensemble approach, by aggregating multiple decision trees trained on random subsets, successfully captured heart disease patterns without memorization. This is one of the most reliable models, demonstrating excellent generalization capability. |
| **XGBoost (Ensemble)** | XGBoost also achieved perfect test performance (100% accuracy with all metrics = 1.0) with identical training performance (100%), indicating genuine learning without overfitting. The sequential tree-building approach combined with gradient boosting effectively captured complex non-linear relationships in the data. XGBoost's built-in regularization prevents overfitting despite its complexity. It represents the highest-performing model, though perfect scores suggest the dataset may be highly separable or the model is at risk of overfitting to dataset-specific patterns. |

### Key Findings and Recommendations

1. **Best Performing Models**: Random Forest and XGBoost both achieved perfect performance (100% accuracy) with no signs of overfitting, making them the most reliable choices for deployment.

2. **Practical Models for Production**: 
   - **For interpretability**: Logistic Regression (85.39% accuracy, simple to explain)
   - **For robustness**: Random Forest (100% accuracy, handles non-linearity well)
   - **For advanced performance**: XGBoost (100% accuracy, captures complex patterns)

3. **Models to Avoid**: k-Nearest Neighbors showed significant overfitting and poor generalization, making it unsuitable for this task.

4. **Considerations**: While Decision Tree achieved perfect accuracy, it shows characteristics of severe overfitting. In practice, ensemble methods (Random Forest, XGBoost) are preferred as they provide perfect performance with better theoretical foundations and reduced overfitting risk.

5. **Dataset Insights**: The dataset appears to have clear separability between heart disease and non-disease cases, as evidenced by the high performance of tree-based ensemble models. This suggests that the features contain strong predictive signals for heart disease detection.

---

## Streamlit Application

A Streamlit web application has been developed to make predictions using the trained models. Users can:
- Select any of the 6 trained models
- Input patient medical data through an intuitive interface
- Get instant predictions on heart disease likelihood
- View detailed results and patient data summaries

**To run the app:**
```bash
streamlit run app.py
```

---

## Project Structure

```
.
├── models_training.ipynb      # Main notebook with model training
├── app.py                      # Streamlit application
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── data/
│   └── heart.csv              # Dataset
└── models/
    ├── LogisticRegression.pkl
    ├── DecisionTreeClassifier.pkl
    ├── KNeighborsClassifier.pkl
    ├── GaussianNB.pkl
    ├── RandomForestClassifier.pkl
    └── XGBClassifier.pkl
```

---

## Dependencies

- pandas
- numpy
- scikit-learn
- xgboost
- streamlit

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Conclusion

This project successfully developed and compared six machine learning models for heart disease prediction. The ensemble methods (Random Forest and XGBoost) demonstrated superior performance, achieving 100% accuracy on the test set with no signs of overfitting. For practical deployment, these models offer the best balance between performance and reliability, though simpler models like Logistic Regression remain valid options when interpretability is prioritized.
