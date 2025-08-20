# 🏦 Bank Marketing Campaign Prediction

This project focuses on a classic and high-impact business problem: predicting the success of a bank's direct marketing campaign. The goal is to build a logistic regression model that can identify clients who are most likely to subscribe to a term deposit, allowing the bank to optimize its marketing efforts and improve campaign efficiency.

## 📊 Dataset

The project uses the Bank Marketing Dataset from the UCI Machine Learning Repository, which contains data from a Portuguese banking institution.

- **Data Source:** Bank Marketing Dataset on data.world https://data.world/data-society/bank-marketing-data
- **File Used:** `bank-full.csv` (45,211 records)

### Feature Descriptions

The dataset includes client demographic data, their relationship with the bank, and details related to the marketing campaign:

- **Client Data:** age, job, marital, education, default, balance, housing, loan.
- **Campaign Data:** contact, month, day, duration (length of the call).
- **History:** campaign (number of contacts this campaign), pdays (days since last contact), previous (contacts before this campaign), poutcome (previous outcome).
- **Target Variable (y):** yes or no indicating if the client subscribed to a term deposit.

## 🧹 Data Cleaning & Preprocessing

- **Binary Encoding:** All features with 'yes'/'no' values (default, housing, loan, and the target y) were converted to a numerical format (1/0). The target column y was renamed to deposit for clarity.
- **Handling Class Imbalance:** The dataset was significantly imbalanced. To address this, two primary techniques were implemented and compared during the modeling phase:
    - **Class Weighting:** Using the `class_weight='balanced'` parameter in LogisticRegression to give more importance to the minority class (successful subscriptions).
    - **SMOTE (Synthetic Minority Over-sampling Technique):** Using SMOTE to generate new, synthetic examples of the minority class in the training data to create a balanced dataset.

## 📈 Exploratory Data Analysis (EDA)

The EDA focused on identifying the key factors that influence a successful subscription.

### Subscription Distribution

![Subscription Distribution](images/01_deposit_distribution.png)

- **Analysis:** The initial analysis confirmed a significant class imbalance. The vast majority of clients did not subscribe, making it crucial to use specialized techniques to build an effective predictive model.

### Key Feature Analysis

![Duration vs Subscription](images/02_duration_vs_subscription.png)


- **Analysis:** The visualizations revealed powerful predictors:
    - **Call Duration:** There is a dramatic difference in call length between successful and unsuccessful outcomes. Longer, more engaging calls are highly correlated with a 'yes' subscription.
    - **Previous Campaign Success:** The poutcome chart clearly shows that clients whose previous campaign was a 'success' are overwhelmingly likely to subscribe again.
![Categorical Features vs Subscription](images/03_categorical_features_vs_subscription.png)


## 🤖 Model Training

A critical aspect of this project was addressing the data leakage potential of the duration feature. Since the call duration is only known after a call is made, it cannot be used for a realistic predictive model that aims to decide who to call.

To handle this, two distinct experiments were conducted:

- **Benchmark Model (with duration):** A model trained including the duration feature. This serves as a "cheating" benchmark to understand the theoretical maximum performance if we had perfect future information.
- **Realistic Model (without duration):** A model trained after dropping the duration feature. This is the practical, usable model that solves the business problem of identifying promising clients before a campaign begins.

### Model Performance

Both the class_weight and SMOTE techniques were applied to both the Benchmark and Realistic models.

| Experiment                  | Imbalance Technique | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | Accuracy |
|-----------------------------|---------------------|-----------------|--------------|----------------|----------|
| Benchmark (with duration)   | class_weight        | 0.42            | 0.82         | 0.55           | 0.85     |
| Benchmark (with duration)   | SMOTE               | 0.42            | 0.80         | 0.55           | 0.85     |
| Realistic (no duration)     | class_weight        | 0.27            | 0.62         | 0.37           | 0.76     |
| Realistic (no duration)     | SMOTE               | 0.27            | 0.62         | 0.37           | 0.76     |

**Conclusion:** The Realistic Predictive Model is the chosen model for deployment. Both the class_weight and SMOTE techniques yielded identical, strong results. The model achieves a Recall of 62%, meaning it can successfully identify 62% of all potential subscribers before any calls are made. Given its simplicity, the class_weight version was selected. This provides the bank with a powerful and actionable tool to significantly improve marketing efficiency.

- The final model's predictions are very close to the actual values.  
  ![Confusion Matrix Realistic](images/04_confusion_matrix_realistic.png)
- Feature importance analysis shows which features most strongly influence subscription.  
  ![Feature Importance Realistic](images/05_feature_importance_realistic.png)


## 🚀 Web Application

A user-friendly web application was built using Streamlit to serve the trained realistic model pipeline.

**Features:**

- Interactive inputs for all necessary client and campaign details.
- Real-time prediction of whether a client is likely to subscribe to a term deposit.
- A clean, multi-column layout for an intuitive user experience.

## 📁 Project Structure

```
Day10/
├── app.py                        # Streamlit web application for bank marketing campaign prediction
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── bank_pipeline.pkl             # Trained machine learning pipeline (preprocessing + model)
├── unique_categories.pkl         # Pickled unique category values for categorical features
├── data/
│   ├── bank_cleaned.csv          # Cleaned and preprocessed dataset ready for modeling
│   └── bank-full.csv             # Original raw bank marketing data from UCI/data.world
├── images/
│   ├── 01_deposit_distribution.png             # Subscription distribution plot (class imbalance)
│   ├── 02_duration_vs_subscription.png         # Call duration vs subscription visualization
│   ├── 03_categorical_features_vs_subscription.png  # Categorical features vs subscription plot
│   ├── 04_confusion_matrix_realistic.png       # Confusion matrix for realistic model
│   └── 05_feature_importance_realistic.png     # Feature importance for realistic model
├── notebooks/
│   ├── EDA.ipynb                 # Exploratory Data Analysis notebook
│   └── model_training.ipynb      # Model training and evaluation notebook
```
- Each file and folder supports a specific stage: data collection, cleaning, analysis,

## ⚙️ How to Run the Project Locally

**Clone the Repository:**
```bash
git clone <repository-url>
cd <repository-directory>
```

**Install Dependencies:**  
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

**Run the Streamlit App:**
```bash
streamlit run app.py
```

Open your web browser and navigate to the local URL provided by Streamlit (usually http://localhost:8501).

