

# Modeling_Car_Insurance_Claim_Outcomes
Using a univariate logistic regression to identify the single feature that results in the best-performing model.


## Table of Contents
- [Project Overview](#project-overview)
- [Data Sources and Description](#data-sources-and-description)
- [Tools Used](#tools-used)
- [Data Cleaning and Preparation](#data-cleaning-and-preparation)
- [Analysis](#analysis)
- [Results and Findings](#results-and-findings)
- [Limitations and Recommendations](#limitations-and-recommendations)
- [Limitations](#limitations)
- [References](#references)

### **Project Overview** 
![car](https://github.com/user-attachments/assets/a874c32e-309f-4988-bab9-1ce6e0b82b97)

Insurance companies invest a significant amount of time and money in optimizing their pricing and accurately estimating the likelihood that customers will file a claim. The ultimate goal is to develop a model that predicts whether a customer will file a claim during their insurance policy period. However, our immediate task here is to identify the single feature that results in the best-performing model, as measured by accuracy, so that the insurance company can start with a simple model in production.


### **Data Sources and Description**
The customer data is stored in a CSV file named `car_insurance.csv`; a table detailing the column names and descriptions is shown below.

#### The Metadata

| Column | Description |
|--------|-------------|
| `id` | Unique client identifier |
| `age` | Client's age: <br> <ul><li>`0`: 16-25</li><li>`1`: 26-39</li><li>`2`: 40-64</li><li>`3`: 65+</li></ul> |
| `gender` | Client's gender: <br> <ul><li>`0`: Female</li><li>`1`: Male</li></ul> |
| `driving_experience` | Years the client has been driving: <br> <ul><li>`0`: 0-9</li><li>`1`: 10-19</li><li>`2`: 20-29</li><li>`3`: 30+</li></ul> |
| `education` | Client's level of education: <br> <ul><li>`0`: No education</li><li>`1`: High school</li><li>`2`: University</li></ul> |
| `income` | Client's income level: <br> <ul><li>`0`: Poverty</li><li>`1`: Working class</li><li>`2`: Middle class</li><li>`3`: Upper class</li></ul> |
| `credit_score` | Client's credit score (between zero and one) |
| `vehicle_ownership` | Client's vehicle ownership status: <br><ul><li>`0`: Does not own their vehicle (paying off finance)</li><li>`1`: Owns their vehicle</li></ul> |
| `vehcile_year` | Year of vehicle registration: <br><ul><li>`0`: Before 2015</li><li>`1`: 2015 or later</li></ul> |
| `married` | Client's marital status: <br><ul><li>`0`: Not married</li><li>`1`: Married</li></ul> |
| `children` | Client's number of children |
| `postal_code` | Client's postal code | 
| `annual_mileage` | Number of miles driven by the client each year |
| `vehicle_type` | Type of car: <br> <ul><li>`0`: Sedan</li><li>`1`: Sports car</li></ul> |
| `speeding_violations` | Total number of speeding violations received by the client | 
| `duis` | Number of times the client has been caught driving under the influence of alcohol |
| `past_accidents` | Total number of previous accidents the client has been involved in |
| `outcome` | Whether the client made a claim on their car insurance (response variable): <br><ul><li>`0`: No claim</li><li>`1`: Made a claim</li></ul> |


### **Tools Used**
Python programming language and its data analysis libraries, including Pandas, NumPy, sklearn, and statsmodels, were utilized for data manipulation, modeling, and analysis in this project. Jupyter Notebook was employed as the development environment for coding and documentation.

#### _Import Necessary Libraries_
```py
  # Import necessary libraries
  import pandas as pd
  import numpy as np
  from statsmodels.formula.api import logit, ols
  from sklearn.metrics import accuracy_score
```


### **Data Cleaning and Preparation**
The dataset didn't require cleaning because it's known to be clean; therefore, it was used as imported.

#### _Read The Dataset and View it_
```py
  # import the car data
  df = pd.read_csv(r"C:\Users\username\car_insurance.csv")
  df.head()
```


### **Analysis**
#### Create a function that helps determine the best feature for our model
```py
    # Create feature feature-determining function
    def find_best_feature(df):
        features = [col for col in df.columns if col not in ['id', 'outcome']]
        best_feature = None
        best_accuracy = 0

        for feature in features:
            formula = f"outcome ~ {feature}"
            model = logit(formula=formula, data=df).fit(disp=False)
            predictions = model.predict(df[feature])
            binary_preds = (predictions > 0.5).astype(int)
            acc = accuracy_score(df['outcome'], binary_preds)

            if acc > best_accuracy:
                best_accuracy = acc
                best_feature = feature

        return pd.DataFrame({
            'best_feature': [best_feature],
            'best_accuracy': [best_accuracy]
        })

```
The function find_best_feature(df) performs a univariate logistic regression for each feature in the DataFrame (excluding 'id' and 'outcome'). For each feature:

  - It fits a logistic regression model: `outcome∼feature`
  - It predicts probabilities and thresholds them at 0.5 to get binary predictions.
  - It calculates accuracy by comparing predictions to actual outcomes.
  - It tracks the feature with the highest accuracy.

#### Call the function
```py
  # Assign the function to a variable
  best_feature_df = find_best_feature(df)
  
  # Print out the best feature and the model's accuracy
  print(best_feature_df)
```

### **Results and Findings**
```py
  	   best_feature  best_accuracy
  0  driving_experience         0.7771

```
#### Result Interpretation
Best Feature: `driving_experience`

Accuracy: `77.71%`

This means that among all candidate features, `driving_experience` alone yields the highest predictive accuracy for the binary outcome when used in isolation.

#### Caveats
   - Univariate analysis ignores interactions and multicollinearity. A feature might perform poorly on its own but be powerful in combination.
   - Accuracy alone can be misleading, especially with imbalanced classes.
   - Thresholding at 0.5 is arbitrary—other thresholds might yield better performance depending on the use case.


### **Limitations and Recommendations**
This task has a very narrow scope; a more robust model would require running a multivariate logistic regression with all features and would use cross-validation to validate performance. However, this model was able to identify a key feature that can be further expanded upon by exploring other models.


### References
[background and datasets from datacamp.com can be assessed here](https://www.datacamp.com/datalab/w/d883aee4-0d92-4f6c-a2a0-d9a4890bde8b/edit).
Additional resources include [Accenture via DataCamp](Source: https://www.accenture.com/_acnmedia/pdf-84/accenture-machine-leaning-insurance.pdf) and [pandas](https://pandas.pydata.org/pandas-docs/stable/index.html) documentation.

---


### **Contributors & License**

**Created by:** Martin Unukpo

**Contributions:** We welcome contributions and suggestions to improve the dashboard.

### **Acknowledgments**

A heartfelt thanks to the DataCamp community and all the open-source resources that inspired this project. 

