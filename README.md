# Credit Risk Assessment Using Machine Learning: A Case Study on LendingClub Loans (2007–2014)

## Overview

This project focuses on **credit risk modeling** using historical loan data from **LendingClub**, the world's largest online peer-to-peer (P2P) lending marketplace. The study aims to develop and evaluate machine learning models capable of predicting loan defaults to minimize risk for investors and improve the overall financial sustainability of P2P platforms.

The research utilizes data covering LendingClub loan transactions between 2007 and 2014.

| Detail | Information |
| :--- | :--- |
| **Topic** | Credit Risk Assessment Using Machine Learning: A Case Study on LendingClub Loans (2007–2014) |
| **Institution** | National Economics University, Faculty of Mathematical Economics |
| **Author** | Nguyễn Hoài An (Student’s ID: 11220032) |

## Objectives

The primary objectives of this study include:

1.  **Analyze Credit Risk:** To examine factors that influence the credit risk of P2P loans, including borrower characteristics and loan types.
2.  **Predict Loan Defaults:** To develop and evaluate machine learning models for predicting whether a loan is likely to default.
3.  **Identify Key Features:** To identify the most significant features contributing to loan defaults, such as credit scores, loan amounts, and interest rates.
4.  **Evaluate Model Performance:** To assess the performance of models, including **Logistic Regression** and **CatBoost**, using evaluation metrics like ROC-AUC, PR-AUC, and KS-statistic.

## Data and Scope

### Dataset

The study uses consumer lending data from LendingClub's publicly available loan performance data.

*   **Source:** Loan Data (2007–2014) in the file `loan_data_2007_2014.csv`.
*   **Size:** 466,285 total records with 75 columns.
*   **Key Features:** Includes borrower demographics (e.g., annual income), loan details (e.g., loan amount, interest rate), and FICO scores.

### Target Variable

The multi-class `loan_status` column was converted into a binary target variable named **`bad_loan`**.

*   **Bad Loan (1):** Statuses indicating high credit risk or non-repayment, such as Charged Off, Default, Late (31-120 days), Does not meet the credit policy, Status:Charged Off.
*   **Good Loan (0):** All other loan statuses.

The plot of the binary target variable revealed a **significant class imbalance**, with the majority being 'good' loans, necessitating careful handling strategies.

## Methodology and Model Construction

### Data Preprocessing and Engineering

1.  **Feature Exclusion:** Columns not needed (e.g., `loan_status`, `Unnamed: 0`), columns with >70% missing values (20 columns), identifier features (e.g., `id`, `member id`), and features containing future information (e.g., `next_pymnt_d`) were dropped.
2.  **Feature Selection:** The **Information Value (IV)** method was employed to evaluate predictive power. Features with an IV of less than 0.02 were excluded as weak predictors.
3.  **Feature Transformation (WOE):** Selected features were transformed using **Weight of Evidence (WOE)**. WOE transforms categorical and numerical features into continuous values, linearizing their relationship with the log-odds of the target variable, which enhances model interpretability and stability.
4.  **Data Split:** The dataset was partitioned into a **70% training set** and a **30% testing set**.
5.  **Addressing Data Imbalance:** The **Synthetic Minority Over-sampling Technique (SMOTE)** was applied *only* to the training data to generate synthetic samples for the minority class (bad loans), balancing the class distribution and preventing bias towards the majority class.

### Model Training Algorithms

Two primary algorithms were used to predict credit risk:

1.  **Logistic Regression (LR):** A prevalent statistical technique used to model binary outcome variables by transforming log-odds into a probability via the sigmoid function.
2.  **CatBoost Classifier:** A gradient boosting framework designed for classification, known for its ability to handle categorical features directly using "ordered boosting" and its robustness to overfitting.

### Performance Metrics

Model evaluation utilized several metrics, critical due to the imbalanced nature of the dataset:

*   **ROC-AUC (Area Under the Receiver Operating Characteristic curve):** Measures the model's overall capability to differentiate between the two classes across different thresholds.
*   **PR-AUC (Precision-Recall AUC):** Vital for imbalanced datasets, PR-AUC emphasizes precision and recall, providing a more nuanced assessment of the classifier's ability to identify positive instances (bad loans).
*   **Kolmogorov–Smirnov (KS) Statistic:** Measures the maximum separation between the cumulative distribution functions of the predicted probabilities for the two classes, used to evaluate discriminatory power. A KS value of $\text{KS} \geq 0.40$ indicates a strong model.
*   **Confusion Matrix:** Visualizes model performance by detailing True Positives (TP), True Negatives (TN), False Positives (FP - Type I error), and False Negatives (FN - Type II error).

## Results and Discussion

### Out-of-Sample Performance (Test Set)

The models were evaluated on the 30% test set, yielding the following results:

| Model | ROC AUC | PR AUC | KS |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.83 | 0.28 | 0.49 |
| **CatBoost** | **0.86** | **0.33** | **0.55** |

**CatBoost consistently outperforms Logistic Regression across all three metrics**.

*   **Discriminative Power:** CatBoost's higher ROC-AUC (0.86 vs. 0.83) suggests better overall distinction between good and bad loans.
*   **Imbalance Handling:** CatBoost's better PR-AUC (0.33 vs. 0.28) is crucial in this imbalanced context, indicating superior performance in achieving high precision and recall when identifying the minority class (bad loans).
*   **Class Separation:** CatBoost's higher KS statistic (0.55 vs. 0.49) shows a greater ability to separate the predicted probabilities of the two classes. Since $\text{KS} \geq 0.40$ for both, both are considered "Strong" models.

### Business Implications

The choice of model depends on specific business goals:

*   **Risk Minimization:** **CatBoost** is the preferred model if the priority is minimizing risk and exposure to bad loans, as it has higher sensitivity to the minority class (bad loans). CatBoost was observed to be more effective in capturing high-risk cases.
*   **Customer Retention:** **Logistic Regression** may be preferred if the goal is to maintain customer experience by avoiding unnecessary loan rejections, as it is less likely to mistakenly flag good loans.

***
*Analogy:* Assessing credit risk is like using a metal detector on a crowded beach. Logistic Regression is a detector set conservatively, missing fewer valuable items (good loans wrongly rejected) but potentially overlooking some small, risky objects (missed bad loans). CatBoost, set more aggressively, is better at finding those risky, hard-to-find objects (high-risk loans) but might generate a few more false alarms (good loans wrongly classified as bad), striking a better overall balance for finding risk in an environment where risky loans are rare.
