
import streamlit as st
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Traffic Analytics Dashboard",
    page_icon="🚦",
    layout="wide"
)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Traffic Analytics")
st.sidebar.caption("Traffic Volume Monitoring System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Descriptive Analytics",
        "Predictive Analytics",
        "Prescriptive Analytics"
    ]
)

# ==========================================
# MAIN HEADER
# ==========================================

st.title("Traffic Volume Analytics Dashboard")

st.markdown(
    "Analyze traffic patterns, predict traffic volume, "
    "and support operational decision-making."
)

st.divider()


# ==========================================
# OVERVIEW DASHBOARD
# ==========================================

if page == "Overview":

    st.header("Traffic Overview")
    st.markdown("Key indicators of overall traffic conditions.")

    df = pd.read_csv(APP_DIR / "traffic_data_after_cleaning.csv")
    df["date_time"] = pd.to_datetime(df["date_time"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Observations", f"{len(df):,}")
    col2.metric("Average Traffic", f"{df['traffic_volume'].mean():,.0f}")
    col3.metric("Maximum Traffic", f"{df['traffic_volume'].max():,.0f}")

    peak_hour = df.groupby(
        df["date_time"].dt.hour
    )["traffic_volume"].mean().idxmax()

    col4.metric("Peak Traffic Hour", f"{peak_hour}:00")

    st.divider()

    st.subheader("Overall Traffic Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df["traffic_volume"], bins=30, edgecolor="black")
    ax.set_xlabel("Traffic Volume (Vehicles per Hour)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Traffic Volume")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Average Traffic Volume by Hour")

    hourly = df.groupby(
        df["date_time"].dt.hour
    )["traffic_volume"].mean()

    st.line_chart(hourly)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)



# ==========================================
# DESCRIPTIVE ANALYTICS
# ==========================================

elif page == "Descriptive Analytics":

    st.header("Descriptive Analytics")
    st.markdown("Explore historical traffic patterns and influencing factors.")

    df = pd.read_csv(APP_DIR / "traffic_data_after_cleaning.csv")
    df["date_time"] = pd.to_datetime(df["date_time"])

    df["hour"] = df["date_time"].dt.hour
    df["day_type"] = df["date_time"].dt.dayofweek.map(
        lambda x: "Weekend" if x >= 5 else "Weekday"
    )
    df["holiday_status"] = df["holiday"].apply(
        lambda x: "Holiday" if x != "No Holiday" else "Non-Holiday"
    )

    # 1. Traffic by hour
    st.subheader("1. Average Traffic Volume by Hour")

    hourly = df.groupby("hour")["traffic_volume"].mean()

    st.line_chart(hourly)

    # 2. Weekday vs Weekend
    st.subheader("2. Weekday vs Weekend Traffic")

    day_comparison = df.groupby("day_type")[
        "traffic_volume"
    ].mean()

    st.bar_chart(day_comparison)

    # 3. Weather condition
    st.subheader("3. Traffic Volume by Weather Condition")

    weather = df.groupby("weather_main")[
        "traffic_volume"
    ].mean().sort_values(ascending=False)

    st.bar_chart(weather)

    # 4. Rainfall
    st.subheader("4. Rainfall vs Traffic Volume")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(
        df["rain_1h"],
        df["traffic_volume"],
        alpha=0.3
    )
    ax.set_xlabel("Rainfall (mm/hour)")
    ax.set_ylabel("Traffic Volume")
    ax.set_title("Rainfall vs Traffic Volume")

    st.pyplot(fig)
    plt.close(fig)

    # 5. Temperature
    st.subheader("5. Temperature vs Traffic Volume")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(
        df["temp"] - 273.15,
        df["traffic_volume"],
        alpha=0.3
    )
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Traffic Volume")
    ax.set_title("Temperature vs Traffic Volume")

    st.pyplot(fig)
    plt.close(fig)

    # 6. Holiday
    st.subheader("6. Holiday vs Non-Holiday Traffic")

    holiday_comparison = df.groupby("holiday_status")[
        "traffic_volume"
    ].mean()

    st.bar_chart(holiday_comparison)

    st.divider()

    st.subheader("Descriptive Analytics Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Highest Traffic Hour",
            f"{hourly.idxmax()}:00"
        )

    with col2:
        st.metric(
            "Average Traffic",
            f"{df['traffic_volume'].mean():,.2f}"
        )



# ==========================================
# PREDICTIVE ANALYTICS
# ==========================================

elif page == "Predictive Analytics":

    st.header("Predictive Analytics")
    st.markdown("Traffic volume prediction using Random Forest.")

    # Load prediction results
    predictions = pd.read_csv(APP_DIR / "final_traffic_predictions.csv")

    comparison = pd.read_csv(
        "model_performance_comparison.csv"
    )

    # Model performance
    st.subheader("1. Model Performance Comparison")

    st.dataframe(comparison, use_container_width=True)

    rf_result = comparison[
        comparison["Model"].str.contains(
            "Random Forest", case=False
        )
    ]

    if not rf_result.empty:
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "MAE",
            f"{rf_result.iloc[0]['MAE']:,.2f}"
        )

        col2.metric(
            "RMSE",
            f"{rf_result.iloc[0]['RMSE']:,.2f}"
        )

        col3.metric(
            "R² Score",
            f"{rf_result.iloc[0]['R2']:.4f}"
        )

    # Actual vs predicted
    st.subheader("2. Actual vs Predicted Traffic")

    actual_col = "Actual Traffic"
    predicted_col = "Predicted Traffic"

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        predictions[actual_col],
        predictions[predicted_col],
        alpha=0.4
    )

    minimum = min(
        predictions[actual_col].min(),
        predictions[predicted_col].min()
    )

    maximum = max(
        predictions[actual_col].max(),
        predictions[predicted_col].max()
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    ax.set_xlabel("Actual Traffic")
    ax.set_ylabel("Predicted Traffic")
    ax.set_title("Actual vs Predicted Traffic")

    st.pyplot(fig)
    plt.close(fig)

    # Prediction error
    st.subheader("3. Prediction Error Distribution")

    error = (
        predictions[actual_col] -
        predictions[predicted_col]
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(error, bins=40, edgecolor="black")
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")
    ax.set_title("Prediction Error Distribution")

    st.pyplot(fig)
    plt.close(fig)

    # Feature importance
    st.subheader("4. Random Forest Feature Importance")

    if os.path.exists("random_forest_feature_importance.csv"):

        importance = pd.read_csv(
            "random_forest_feature_importance.csv"
        )

        importance = importance.sort_values(
            importance.columns[-1],
            ascending=True
        )

        st.bar_chart(
            importance.set_index(
                importance.columns[0]
            )[importance.columns[-1]]
        )

    else:
        st.warning("Feature importance file not found.")

    # Traffic level
    st.subheader("5. Traffic Level Prediction")

    if "Predicted Level" in predictions.columns:

        level_counts = predictions[
            "Predicted Level"
        ].value_counts()

        st.bar_chart(level_counts)

    # Prediction error by hour
    st.subheader("6. Prediction Error by Hour")

    if "hour" in predictions.columns:

        predictions["Absolute Error"] = (
            predictions[actual_col] -
            predictions[predicted_col]
        ).abs()

        hourly_error = predictions.groupby(
            "hour"
        )["Absolute Error"].mean()

        st.line_chart(hourly_error)

    st.success("Predictive Analytics loaded successfully!")


# ==========================================
# PRESCRIPTIVE ANALYTICS
# ==========================================

elif page == "Prescriptive Analytics":

    st.header("Prescriptive Analytics")
    st.markdown(
        "Traffic risk assessment and operational recommendations."
    )

    # 1. Traffic risk distribution
    st.subheader("1. Traffic Risk Distribution")

    risk = pd.read_csv(APP_DIR / "traffic_risk_summary.csv")

    risk_count = risk.set_index("Traffic_Risk")[
        "Observation_Count"
    ]

    st.bar_chart(risk_count)

    # 2. Traffic risk summary
    st.subheader("2. Traffic Risk Summary")

    st.dataframe(risk, use_container_width=True)

    # 3. Critical traffic periods
    st.subheader("3. Critical Traffic Periods")

    critical = pd.read_csv(APP_DIR / "critical_traffic_periods.csv")

    st.dataframe(
        critical.sort_values(
            "Average_Predicted_Traffic",
            ascending=False
        ),
        use_container_width=True
    )

    st.bar_chart(
        critical.set_index("hour")[
            "Average_Predicted_Traffic"
        ]
    )

    # 4. Traffic management scenarios
    st.subheader("4. Traffic Management Scenarios")

    scenarios = pd.read_csv(
        "traffic_management_scenarios.csv"
    )

    st.dataframe(
        scenarios,
        use_container_width=True
    )

    # 5. Operational resource allocation
    st.subheader("5. Operational Resource Allocation")

    allocation = pd.read_csv(APP_DIR / "resource_allocation.csv")

    st.dataframe(
        allocation,
        use_container_width=True
    )

    st.bar_chart(
        allocation.set_index("Traffic_Risk")[
            "Resource_Allocation_Percentage"
        ]
    )

    # 6. Business recommendations
    st.subheader("6. Business Recommendations")

    recommendations = pd.read_csv(
        "final_business_recommendations.csv"
    )

    for _, row in recommendations.iterrows():

        with st.expander(str(row["Finding"])):

            st.write("**Evidence:**", row["Evidence"])

            st.write(
                "**Recommended Strategy:**",
                row["Recommended_Strategy"]
            )

            st.write(
                "**Expected Business Benefit:**",
                row["Expected_Business_Benefit"]
            )

    st.success("Prescriptive Analytics loaded successfully!")

# ==========================================
# FOOTER
# ==========================================

st.divider()
st.caption("Traffic Analytics Project | 2012–2018")
