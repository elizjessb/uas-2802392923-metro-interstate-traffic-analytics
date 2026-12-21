# Metro Interstate Traffic Analytics

## 1. Project Information

- **Name:** Jessica Budianto
- **Student ID (NIM):** 2802392923
- **Class:** LA18
- **Project:** UAS Take-Home Project – Business Analytics

## 2. Project Overview

This project analyzes hourly traffic volume on Interstate 94 (I-94), located between Minneapolis and St. Paul, Minnesota, United States. Using the Metro Interstate Traffic Volume dataset, the analysis explores traffic patterns based on time, weather conditions, and holidays. The project applies descriptive, predictive, and prescriptive analytics to understand traffic behavior, predict hourly traffic volume, and provide data-driven recommendations for traffic management and resource allocation. A machine learning model, particularly Random Forest Regression, is used to estimate traffic volume and support traffic risk identification.

## 3. Dataset Source

- **Dataset Name:** Metro Interstate Traffic Volume
- **Creator:** John Hogue
- **Source:** [UCI Machine Learning Repository – Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
- **DOI:** https://doi.org/10.24432/C5X60B
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Data Period:** October 2012 – September 2018
- **Original Records:** 48,204 rows

The dataset contains hourly traffic volume observations along with weather conditions and holiday information. The target variable is `traffic_volume`, representing the number of vehicles recorded per hour.

**Dataset Citation:**

Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B

## 4. Business Case

Traffic congestion can affect travel time, transportation efficiency, and road management. Understanding when traffic volume increases and identifying periods with potentially high traffic demand can help transportation authorities plan traffic management activities more effectively.

This project focuses on analyzing historical traffic patterns and predicting hourly traffic volume to support better planning and resource allocation decisions.

### Key Business Questions

**1. Descriptive Analytics – Understanding Traffic Patterns**

How does traffic volume vary across different hours of the day, days of the week, and weather conditions, and when do the highest traffic volumes typically occur?

*Objective:* Identify traffic patterns, peak hours, low-traffic periods, and the relationship between traffic volume and contextual factors such as weather and holidays.

**2. Predictive Analytics – Forecasting Traffic Volume**

How accurately can machine learning models predict hourly traffic volume using temporal features, weather conditions, and holiday information?

*Objective:* Develop and evaluate predictive models to estimate hourly traffic volume. Model performance is assessed using MAE, RMSE, and R², with Random Forest Regression selected based on its evaluation results.

**3. Prescriptive Analytics – Supporting Traffic Management Decisions**

Based on predicted traffic volume, which time periods should be prioritized for traffic management, and how should available resources be allocated across different traffic risk levels?

*Objective:* Classify predicted traffic volume into Low, Medium, and High categories, identify critical traffic periods, and propose resource allocation strategies to support traffic management planning.

## 5. Project Methodology

The project follows a data analytics pipeline consisting of the following stages:

1. **Data Understanding:** Examine the dataset structure, variables, data types, and initial data quality.
2. **Data Cleaning and Preprocessing:** Handle missing values, duplicate records, invalid values, and repeated timestamps.
3. **Feature Engineering:** Create time-based features such as hour, day of the week, month, weekend indicators, and rush-hour indicators.
4. **Descriptive Analytics:** Analyze traffic patterns and relationships between traffic volume and relevant variables.
5. **Predictive Analytics:** Train and evaluate machine learning models to predict hourly traffic volume.
6. **Prescriptive Analytics:** Identify traffic risk levels, critical periods, and potential resource allocation strategies.
7. **Dashboard Development:** Present key findings, model predictions, and recommendations through an interactive dashboard.

## 6. Dashboard

The interactive dashboard provides an overview of the analytical results through KPI cards, visualizations, traffic predictions, and management recommendations.

**Public Dashboard:**  
[Open Metro Interstate Traffic Analytics Dashboard](https://metro-interstate-traffic-analytics-lpuasw6euatyqvppwjacmn.streamlit.app/)

The dashboard is developed using **Streamlit Community Cloud** and is publicly accessible.

## 7. Repository Structure

```text
uas-2802392923-metro-interstate-traffic-analytics/
│
├── README.md
├── requirements.txt
│
├── report/
│   └── Report_2802392923_Jessica_Budianto.pdf
│
├── notebook/
│   └── Metro_Interstate_Traffic_Analytics.ipynb
│
├── dashboard/
│   ├── app.py
│   ├── README.md
│   ├── requirements.txt
│   └── [Supporting CSV files]
│
├── data/
│   ├── raw/
│   └── processed/
│
└── pipeline/
    └── data_pipeline.png
```

## 8. Instructions to Run the Notebook

To reproduce the analysis:

1. Clone or download this repository.
2. Make sure Python is installed.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Open the notebook located in the `notebook/` folder using Jupyter Notebook or Google Colab.
5. Ensure the dataset files are placed in their corresponding directories.
6. Run the notebook from beginning to end using **Restart and Run All**.

The notebook contains the complete data preparation, descriptive analytics, predictive modeling, and prescriptive analytics processes.

## 9. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab
- Streamlit
- GitHub

## 10. AI Tool Usage Disclosure

AI tools were used as supporting resources during the project for brainstorming, understanding analytical concepts, assisting with code development and debugging, and improving documentation. All analytical decisions, data processing results, model evaluations, and final interpretations were reviewed and validated by the student.

---

**Project:** Metro Interstate Traffic Analytics  
**Course:** Business Analytics – UAS Take-Home Project
