# ⚡ Smart Energy Consumption Forecasting & Anomaly Detection

## What is this project?

Most homes only learn how much electricity they used when the bill arrives. This project helps people understand their usage earlier, so they can save energy and money.

It does four things:

1. **Predicts** electricity use for the coming hours or days.
2. **Finds unusual usage**, such as sudden spikes or drops.
3. **Explains** the reason behind predictions and alerts in simple words.
4. **Shows everything in a dashboard**, with cost estimates and saving tips.

## How it works

1. **Collect data:** we use household electricity readings from the UCI dataset (2006 to 2010), or your own CSV file.
2. **Clean it:** fill small gaps and combine the readings into hours and days.
3. **Find patterns:** look at the time, day, month and past usage.
4. **Predict and check:** forecast future usage and flag anything unusual.
5. **Explain and display:** show the results in the dashboard.

## Technologies used and why

| Technology | What it does | Why we use it |
|---|---|---|
| **Python** | The main programming language | It's easy to read and has many tools for data and machine learning |
| **Pandas and NumPy** | Clean and organise the data | They handle large tables and calculations quickly |
| **Scikit-learn** | Provides Linear Regression, Random Forest and Isolation Forest | It offers reliable, ready-to-use machine learning models |
| **Linear Regression** | A basic prediction model | It gives a simple starting point to compare others against |
| **Random Forest** | Predicts by combining many decision trees | It can learn more complex usage patterns |
| **XGBoost** | Builds trees one after another, each fixing earlier mistakes | It gave the best daily results and was almost tied with Random Forest hourly |
| **Isolation Forest** | Detects unusual readings | It works without examples labelled as faults |
| **SHAP** | Shows what influenced each prediction | It helps people understand and trust the results |
| **Streamlit** | Creates the interactive dashboard | It lets us build a web app using only Python |
| **Pytest** | Tests the code | It helps catch mistakes early |

## How to run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first start takes about a minute because the models need to be trained.

## Limitations

* It was tested on data from only one home.
* It doesn't consider weather or how many people are at home.
* Predictions become less certain further into the future.
* An unusual reading doesn't always mean something is broken.