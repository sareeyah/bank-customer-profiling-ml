# Bank Customer Profiling & Predictive Classification

A machine learning classification project analyzing banking customer demographics and macroeconomic indicators to predict customer outcomes (`y`) using **Random Forest** and **K-Nearest Neighbors (KNN)**. This project demonstrates data preprocessing, pattern recognition, and classification risk evaluation (False Positives vs. False Negatives) applicable to banking compliance, KYC profiling, and transaction monitoring workflows.

## Dataset Overview
* **Source:** [UCI Machine Learning Repository - Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
* **Target Variable (`y`):** Binary classification (`0` = No, `1` = Yes)
* **Selected Features:**
  * `age`: Customer age
  * `default`: Credit in default status (`0` = No/Unknown, `1` = Yes)
  * `cons.price.idx`: Consumer price index (monthly indicator)
  * `cons.conf.idx`: Consumer confidence index (monthly indicator)

## Tech Stack & Libraries
* **Language:** Python (Google Colab)
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (`RandomForestClassifier`, `KNeighborsClassifier`, `RandomizedSearchCV`)
* **Visualization:** `matplotlib`, `graphviz`

## Project Workflow
1. **Data Preprocessing & Feature Mapping:** Cleaned categorical variables (`yes`/`no`/`unknown`) into binary format (`1`/`0`) and isolated key demographic and credit-risk indicators.
2. **Data Splitting:** Split the dataset into 80% training and 20% testing sets to prevent data leakage and ensure reliable model evaluation.
3. **Model Development & Optimization:**
   * Built a baseline **Random Forest** classifier and visualized decision tree logic using `graphviz`.
   * Conducted hyperparameter tuning via `RandomizedSearchCV` to optimize tree depth and estimator count.
   * Built a **KNN** classifier (`k=15`) and evaluated accuracy across `k = 1` to `30` to determine the optimal neighbor threshold.
4. **Risk & Alert Evaluation:** Assessed model predictions using a **Confusion Matrix**, **Precision**, and **Recall** to analyze trade-offs between false alerts (False Positives) and missed detections (False Negatives).

## Model Performance
* **KNN Classifier (`k=15`):** **89.15% Accuracy** (Precision: `0.54`, Recall: `0.22`)
* **Random Forest Classifier:** **88.99% Accuracy**

## Key Takeaways for Banking & Risk Analytics
* **Handling Imbalanced Data:** In banking datasets (similar to AML/fraud detection), positive target cases represent a small minority. High overall accuracy (~89%) does not guarantee high recall, highlighting the importance of evaluating Confusion Matrices rather than relying on accuracy alone.
* **Alert Optimization:** Balancing Precision and Recall is critical in compliance environments to minimize false alerts while capturing true high-risk or high-propensity customer profiles.

## How to Run
1. Download `bank_data.csv` from the UCI repository link above.
2. Open the `.ipynb` notebook in **Google Colab** or **Jupyter Notebook**.
3. Run the cells sequentially and upload `bank_data.csv` when prompted.

