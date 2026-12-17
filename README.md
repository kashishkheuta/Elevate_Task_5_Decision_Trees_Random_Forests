# Task 5: Decision Trees and Random Forests

## Objective
To learn tree-based machine learning models for classification, analyze overfitting, compare model performance, understand feature importance and evaluate models using cross-validation.

## Dataset
**Breast Cancer Wisconsin Dataset**

- Total records: 569
- Input features: 30
- Target column: 1
- Classes: Malignant (0) and Benign (1)
- Missing values: 0

The dataset was loaded using Scikit-learn's `load_breast_cancer()` function and saved as `breast_cancer.csv`.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Implementation

### 1. Decision Tree Classifier
Trained a Decision Tree Classifier and evaluated its accuracy.

### 2. Overfitting Analysis
Compared training and testing accuracy at different tree depths. Maximum depths of 3 and 4 achieved the highest test accuracy in this experiment.

### 3. Random Forest Classifier
Trained a Random Forest with 100 decision trees and compared its performance with a single Decision Tree.

### 4. Feature Importance
Identified the most influential features used by the Random Forest model.

Top features:
- Worst area
- Worst concave points
- Worst radius
- Mean concave points
- Worst perimeter

### 5. Cross-Validation
Performed 5-fold cross-validation to evaluate model performance across different data splits.

## Results

| Model | Test Accuracy | Mean CV Accuracy |
|---|---:|---:|
| Decision Tree (unrestricted) | 91.23% | 91.91% (depth 3 model) |
| Random Forest | 95.61% | 95.61% |

## Conclusion
Random Forest achieved better test accuracy than the unrestricted Decision Tree in this experiment. Controlling Decision Tree depth helped reduce overfitting. Cross-validation was used to assess model consistency.

## Project Structure

```text
Elevate_Task5/
├── task5.py
├── breast_cancer.csv
├── README.md
├── plots/
│   ├── decision_tree.png
│   └── feature_importance.png
└── screenshots/
```

## How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn graphviz
```

Run the project:

```bash
python task5.py
```

## Learning Outcomes
- Understood Decision Tree classification.
- Learned how to control overfitting using maximum tree depth.
- Implemented Random Forest classification.
- Compared classification accuracy.
- Interpreted feature importance.
- Evaluated models using cross-validation.

**Note:** This project is for educational machine learning purposes only and is not intended for medical diagnosis.
