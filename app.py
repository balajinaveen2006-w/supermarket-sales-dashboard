import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="Supermarket Sales Dashboard",
    layout="wide"
)

st.title("🛒 Supermarket Sales Dashboard")
st.markdown("Interactive Sales Analytics Dashboard")

# ----------------------------------
# LOAD DATA
# ----------------------------------
data = pd.read_csv("SuperMarket Analysis.csv")

# ----------------------------------
# SIDEBAR FILTERS
# ----------------------------------
st.sidebar.header("🔍 Dashboard Filters")

selected_city = st.sidebar.selectbox(
    "Select City",
    ["All"] + list(data['City'].unique())
)

selected_product = st.sidebar.selectbox(
    "Select Product Line",
    ["All"] + list(data['Product line'].unique())
)

if selected_city != "All":
    data = data[data['City'] == selected_city]

if selected_product != "All":
    data = data[data['Product line'] == selected_product]

# ----------------------------------
# DATA PREPROCESSING
# ----------------------------------
data['Date'] = pd.to_datetime(data['Date'])
data['Day'] = data['Date'].dt.day_name()

if 'Invoice ID' in data.columns:
    del data['Invoice ID']

data['Time'] = pd.to_datetime(
    data['Time'],
    format='%I:%M:%S %p'
)

# ----------------------------------
# TIME PERIOD
# ----------------------------------
def Get_time_period(time):
    hour = time.hour

    if 6 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 17:
        return "Afternoon"
    elif 17 <= hour < 21:
        return "Evening"
    else:
        return "Night"

data['Time_period'] = data['Time'].apply(Get_time_period)

data['Hour'] = data['Time'].dt.hour

# ----------------------------------
# SALES ANALYSIS
# ----------------------------------
day_sales = data.groupby('Day')['Sales'].sum().sort_values(ascending=False)

mostselled_products = (
    data.groupby('Product line')['Sales']
    .sum()
    .sort_values(ascending=False)
)

MostSelled_Quantity = (
    data.groupby('Product line')['Quantity']
    .sum()
    .sort_values(ascending=False)
)

product_day_sales = (
    data.groupby(['Product line', 'Day'])['Sales']
    .sum()
    .unstack()
)

payment = (
    data.groupby('Payment')['Sales']
    .sum()
    .sort_values(ascending=False)
)

gender_sales = (
    data.groupby('Gender')['Sales']
    .sum()
    .sort_values(ascending=False)
)

timesales = (
    data.groupby('Time_period')['Sales']
    .sum()
    .sort_values(ascending=False)
)

city_lvl = (
    data.groupby('City')['Sales']
    .sum()
    .sort_values(ascending=False)
)

branch_lvl = (
    data.groupby('Branch')['Sales']
    .sum()
    .sort_values(ascending=False)
)

hour_sales = (
    data.groupby('Hour')['Sales']
    .sum()
    .sort_index()
)

# ----------------------------------
# PROFIT ANALYSIS
# ----------------------------------
if 'gross income' in data.columns:

    data['Profit'] = data['gross income']

    profit_product = (
        data.groupby('Product line')['Profit']
        .sum()
        .sort_values(ascending=False)
    )

    profit_city = (
        data.groupby('City')['Profit']
        .sum()
        .sort_values(ascending=False)
    )

    total_profit = data['Profit'].sum()

else:
    data['Profit'] = 0
    total_profit = 0

# ----------------------------------
# KPI CARDS
# ----------------------------------
total_sales = data['Sales'].sum()
total_orders = len(data)
avg_sales = data['Sales'].mean()
best_product = mostselled_products.idxmax()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("💰 Total Sales", f"${total_sales:,.2f}")
col2.metric("🧾 Orders", total_orders)
col3.metric("📈 Avg Sale", f"${avg_sales:.2f}")
col4.metric("🏆 Best Product", best_product)
col5.metric("💵 Profit", f"${total_profit:,.2f}")

# ----------------------------------
# CUSTOMER SEGMENTATION
# ----------------------------------
segment_data = data[['Sales', 'Quantity', 'Profit']]

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

data['Customer_Segment'] = kmeans.fit_predict(segment_data)

# ----------------------------------
# CHART 1
# ----------------------------------
st.subheader("📆 Total Sales by Day")

fig1, ax1 = plt.subplots()
day_sales.plot(kind='bar', color='skyblue', ax=ax1)
plt.xticks(rotation=45)
st.pyplot(fig1)

# ----------------------------------
# CHART 2
# ----------------------------------
st.subheader("💰 Top Selling Products by Revenue")

fig2, ax2 = plt.subplots()
mostselled_products.plot(kind='bar', color='orange', ax=ax2)
plt.xticks(rotation=45)
st.pyplot(fig2)

# ----------------------------------
# CHART 3
# ----------------------------------
st.subheader("📦 Top Selling Products by Quantity")

fig3, ax3 = plt.subplots()
MostSelled_Quantity.plot(kind='bar', color='green', ax=ax3)
plt.xticks(rotation=45)
st.pyplot(fig3)

# ----------------------------------
# CHART 4
# ----------------------------------
st.subheader("🔥 Product Sales by Day Heatmap")

fig4, ax4 = plt.subplots(figsize=(10, 6))
sns.heatmap(
    product_day_sales,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu",
    ax=ax4
)
st.pyplot(fig4)

# ----------------------------------
# CHART 5
# ----------------------------------
st.subheader("🕒 Sales by Time Period")

fig5, ax5 = plt.subplots()
timesales.plot(
    kind='pie',
    autopct='%1.1f%%',
    startangle=90,
    ax=ax5
)
ax5.set_ylabel('')
st.pyplot(fig5)

# ----------------------------------
# CHART 6
# ----------------------------------
st.subheader("👨‍🦰👩‍🦰 Sales by Gender")

fig6, ax6 = plt.subplots()
gender_sales.plot(
    kind='pie',
    autopct='%1.1f%%',
    ax=ax6
)
ax6.set_ylabel('')
st.pyplot(fig6)

# ----------------------------------
# CHART 7
# ----------------------------------
st.subheader("💳 Payment Method Sales")

fig7, ax7 = plt.subplots()
payment.plot(kind='bar', color='purple', ax=ax7)
st.pyplot(fig7)

# ----------------------------------
# CHART 8
# ----------------------------------
st.subheader("🏙️ Sales by City")

fig8, ax8 = plt.subplots()
city_lvl.plot(kind='bar', color='teal', ax=ax8)
st.pyplot(fig8)

# ----------------------------------
# CHART 9
# ----------------------------------
st.subheader("🏢 Branch Performance")

fig9, ax9 = plt.subplots()
branch_lvl.plot(kind='bar', color='brown', ax=ax9)
st.pyplot(fig9)

# ----------------------------------
# CHART 10
# ----------------------------------
st.subheader("⏰ Hour-wise Sales")

fig10, ax10 = plt.subplots()

hour_sales.plot(
    kind='line',
    marker='o',
    ax=ax10
)

ax10.set_xlabel("Hour")
ax10.set_ylabel("Sales")

st.pyplot(fig10)

# ----------------------------------
# PROFIT CHARTS
# ----------------------------------
if total_profit > 0:

    st.subheader("💹 Profit by Product Line")

    fig11, ax11 = plt.subplots()

    profit_product.plot(
        kind='bar',
        color='darkgreen',
        ax=ax11
    )

    plt.xticks(rotation=45)

    st.pyplot(fig11)

    st.subheader("📈 Profit by City")

    fig12, ax12 = plt.subplots()

    profit_city.plot(
        kind='bar',
        color='darkorange',
        ax=ax12
    )

    st.pyplot(fig12)

# ----------------------------------
# CUSTOMER SEGMENTATION
# ----------------------------------
st.subheader("👥 Customer Segmentation (K-Means)")

fig13, ax13 = plt.subplots()

ax13.scatter(
    data['Sales'],
    data['Quantity'],
    c=data['Customer_Segment']
)

ax13.set_xlabel("Sales")
ax13.set_ylabel("Quantity")

st.pyplot(fig13)

# ----------------------------------
# SEGMENT SUMMARY
# ----------------------------------
st.subheader("📊 Segment Summary")

segment_summary = (
    data.groupby('Customer_Segment')
    .agg({
        'Sales': 'mean',
        'Quantity': 'mean',
        'Profit': 'mean'
    })
    .round(2)
)

st.dataframe(segment_summary)

# ----------------------------------
# TOP / BOTTOM PRODUCTS
# ----------------------------------
st.subheader("🏆 Top 5 Products")
st.dataframe(mostselled_products.head(5))

st.subheader("📉 Bottom 5 Products")
st.dataframe(mostselled_products.tail(5))

# ----------------------------------
# BUSINESS INSIGHTS
# ----------------------------------
st.subheader("📈 Business Insights")

st.success(f"Highest Sales Day: {day_sales.idxmax()}")
st.success(f"Best Selling Product: {mostselled_products.idxmax()}")
st.success(f"Top Payment Method: {payment.idxmax()}")
st.success(f"Top Sales City: {city_lvl.idxmax()}")

if total_profit > 0:
    st.success(
        f"Most Profitable Product: {profit_product.idxmax()}"
    )

# ----------------------------------
# DOWNLOAD REPORT
# ----------------------------------
st.subheader("📥 Download Report")

csv = data.to_csv(index=False)

st.download_button(
    label="Download CSV Report",
    data=csv,
    file_name="supermarket_sales_report.csv",
    mime="text/csv"
)

# ----------------------------------
# FOOTER
# ----------------------------------
st.markdown("---")
st.markdown(
    "### 🚀 Built with Streamlit, Pandas, Matplotlib, Seaborn & Scikit-Learn"
)