
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned financial data
df = pd.read_csv("company_financials_clean.csv")

# Dashboard title
st.title("Financial Dashboard: Colgate-Palmolive (India) Ltd.")

# ---------------- KPI CARDS ----------------

st.subheader("Latest Financial Performance")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Sales",
    f"{df['Sales'].iloc[-1]:,.2f}"
)

c2.metric(
    "Net Profit",
    f"{df['Net_Profit'].iloc[-1]:,.2f}"
)

c3.metric(
    "OPM %",
    f"{df['OPM_Percent'].iloc[-1]:.2f}%"
)

# Convert Period to date for charts
df["Period"] = pd.to_datetime(df["Period"], format="%b-%Y")
# Create Profit Trend
df["Profit_Trend"] = df["Net_Profit"].diff().apply(
    lambda x: "Profit Grew" if x > 0 else "Profit Declined"
)

df.loc[0, "Profit_Trend"] = "No Previous Data"

# ---------------- CHART 1 ----------------

st.subheader("Sales and Net Profit Trend")

fig1, ax1 = plt.subplots(figsize=(10, 5))

ax1.plot(
    df["Period"],
    df["Sales"],
    marker="o",
    label="Sales"
)

ax1.plot(
    df["Period"],
    df["Net_Profit"],
    marker="o",
    label="Net Profit"
)

ax1.set_xlabel("Period")
ax1.set_ylabel("Amount")
ax1.legend()
ax1.grid()

plt.xticks(rotation=45)

st.pyplot(fig1)

# ---------------- CHART 2 ----------------

st.subheader("Operating Profit Margin")

fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.bar(
    df["Period"].dt.strftime("%b-%Y"),
    df["OPM_Percent"]
)

ax2.set_xlabel("Period")
ax2.set_ylabel("OPM (%)")

plt.xticks(rotation=45)

st.pyplot(fig2)

# ---------------- CHART 3 ----------------

st.subheader("Net Profit by Profit Trend")

plot_df = df[df["Profit_Trend"] != "No Previous Data"]

fig3, ax3 = plt.subplots(figsize=(8, 5))

plot_df.boxplot(
    column="Net_Profit",
    by="Profit_Trend",
    ax=ax3
)

ax3.set_title("Net Profit by Profit Trend")
ax3.set_xlabel("Profit Trend")
ax3.set_ylabel("Net Profit")

plt.suptitle("")

st.pyplot(fig3)

# ---------------- MODEL COMPARISON ----------------

st.subheader("Model Comparison")

model_comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree"
    ],
    "Accuracy": [
        log_accuracy if "log_accuracy" in globals() else 0.0,
        tree_accuracy if "tree_accuracy" in globals() else 0.0
    ]
})

st.dataframe(
    model_comparison,
    use_container_width=True
)

st.caption(
    "Note: Model accuracy is based on a very small quarterly dataset, "
    "so the results should be interpreted cautiously."
)
