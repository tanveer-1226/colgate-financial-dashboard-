import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Colgate Financial Dashboard", layout="wide")

# Load data
df = pd.read_csv("company_financials_clean.csv")

# Convert period and sort chronologically
df["Period"] = pd.to_datetime(df["Period"], format="%b-%Y")
df = df.sort_values("Period").reset_index(drop=True)

# Create required analytical columns inside the app
df["Sales_Growth"] = df["Sales"].pct_change() * 100
df["Net_Profit_Growth"] = df["Net_Profit"].pct_change() * 100

df["Profit_Trend"] = df["Net_Profit"].diff().apply(
    lambda x: "Profit Grew" if x > 0 else "Profit Declined"
)
df.loc[0, "Profit_Trend"] = "No Previous Data"

# Title
st.title("Financial Dashboard: Colgate-Palmolive (India) Ltd.")

# KPI cards
st.subheader("Latest Financial Performance")

c1, c2, c3 = st.columns(3)
c1.metric("Sales", f"{df['Sales'].iloc[-1]:,.2f}")
c2.metric("Net Profit", f"{df['Net_Profit'].iloc[-1]:,.2f}")
c3.metric("OPM %", f"{df['OPM_Percent'].iloc[-1]:.2f}%")

# Chart 1
st.subheader("Sales and Net Profit Trend")

fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(df["Period"], df["Sales"], marker="o", label="Sales")
ax1.plot(df["Period"], df["Net_Profit"], marker="o", label="Net Profit")
ax1.set_xlabel("Period")
ax1.set_ylabel("Amount")
ax1.legend()
ax1.grid()
fig1.autofmt_xdate()
st.pyplot(fig1)

# Chart 2
st.subheader("Operating Profit Margin")

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.bar(df["Period"].dt.strftime("%b-%Y"), df["OPM_Percent"])
ax2.set_xlabel("Period")
ax2.set_ylabel("OPM (%)")
ax2.tick_params(axis="x", rotation=45)
st.pyplot(fig2)

# Chart 3
st.subheader("Net Profit by Profit Trend")

plot_df = df[df["Profit_Trend"] != "No Previous Data"]

fig3, ax3 = plt.subplots(figsize=(8, 5))
plot_df.boxplot(column="Net_Profit", by="Profit_Trend", ax=ax3)
ax3.set_title("Net Profit by Profit Trend")
ax3.set_xlabel("Profit Trend")
ax3.set_ylabel("Net Profit")
plt.suptitle("")
st.pyplot(fig3)

# Machine Learning
st.subheader("Model Comparison")

model_df = df.dropna(
    subset=["Sales_Growth", "OPM_Percent", "Interest", "Other_Income"]
).copy()

X = model_df[
    ["Sales_Growth", "OPM_Percent", "Interest", "Other_Income"]
]
y = model_df["Profit_Trend"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
log_accuracy = accuracy_score(y_test, log_pred)

# Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_test)
tree_accuracy = accuracy_score(y_test, tree_pred)

# Comparison table
model_comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [log_accuracy, tree_accuracy]
})

model_comparison["Accuracy (%)"] = (
    model_comparison["Accuracy"] * 100
).round(2)

st.dataframe(
    model_comparison[["Model", "Accuracy (%)"]],
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Note: Accuracy is calculated dynamically from the financial dataset. "
    "The dataset contains very few quarterly observations, so these results "
    "are highly sensitive to the train-test split and should not be treated "
    "as reliable financial forecasts."
)
