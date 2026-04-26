# 🛒 Amazon Cross-Sell Recommendation System

### Association Rule Mining for Data-Driven Product Recommendations

---

## 🚀 Business Impact

This project transforms transactional Amazon data into a **cross-sell recommendation system** that supports revenue growth and customer engagement.

* 📦 Identify products frequently bought together
* 💡 Generate data-driven product recommendations
* 📈 Increase average order value (AOV)
* 🎯 Support marketing and bundling strategies

👉 Goal: **Turn transaction data into actionable cross-selling insights**

---

## 🎯 Use Case

This system is designed for:

* 🛒 **E-commerce Managers** → optimize product bundles
* 💰 **Marketing Teams** → improve campaign targeting
* 📊 **Data Analysts** → explore customer purchasing patterns
* 📦 **Operations Teams** → manage inventory relationships

### Example

If customers buy:

👉 *Product A → Product B*

Then the system recommends:

👉 *“Customers who bought A also bought B”*

---

## 🧠 Project Overview

This project uses **Association Rule Mining (Apriori algorithm)** to discover relationships between products.

It combines:

* Transaction-level data analysis
* Frequent itemset mining
* Rule generation (support, confidence, lift)
* Visual dashboards and network graphs

👉 Result: **Explainable recommendation system based on real purchasing behavior**

---

## ⚙️ Features

* 🛒 Cross-sell recommendation engine
* 📊 Association rule mining (Apriori)
* 📈 Metrics: support, confidence, lift
* 🔗 Network visualization of product relationships
* 📊 Executive dashboard for business insights
* 🧩 Structured outputs (rules, tables, itemsets)

---

## 🧬 Data Sources

The system uses:

* 📁 Order-level transaction data
* 📦 Product-level purchase combinations

Generated datasets:

* frequent_itemsets.csv
* cross_sell_rules.csv
* cross_sell_table.csv

---

## 🧪 Methodology

### 1. Data Preparation

* Transaction aggregation
* Basket transformation

### 2. Frequent Itemsets

* Identify product combinations
* Apply support threshold

### 3. Association Rules

* Generate rules using Apriori
* Evaluate with:

  * Support
  * Confidence
  * Lift

### 4. Business Interpretation

* Identify strong product relationships
* Translate into recommendations

---

## 📊 Visualization

* 📈 EDA dashboards
* 🔗 Network graphs of product connections
* 📊 Rule strength visualization
* 📦 Executive summary dashboard

---

## 🛠️ Installation

```bash id="cs_install"
git clone https://github.com/Mst-KrgZ/amazon-cross-sell-recommendation-system.git
cd amazon-cross-sell-recommendation-system

pip install -r requirements.txt
streamlit run app.py
```

---

## 📦 Requirements

* Python 3.11
* Pandas / NumPy
* mlxtend (Apriori)
* NetworkX
* Plotly
* Streamlit

---

## 📂 Project Structure

```text id="cs_structure"
amazon-cross-sell-recommendation-system/

├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── amazon_orders_2023_time_series.csv
│   ├── df_time_series.csv
│   ├── cross_sell_rules.csv
│   ├── cross_sell_table.csv
│   └── frequent_itemsets.csv
│
├── images/
│   ├── 01_eda.png
│   ├── 02_network.png
│   ├── 03_rules_detail.png
│   └── 04_executive_dashboard.png
│
└── notebooks/
    └── Task45_CrossSell_Analizi.ipynb
```

---

## 👨‍💻 Author

**Mesut Karagöz**
Data Scientist

🔗 GitHub: https://github.com/Mst-KrgZ
🔗 LinkedIn: https://www.linkedin.com/in/mesut-karagoz-181733260/

---

## ⚡ Final Note

> This project demonstrates how simple but powerful data mining techniques can generate real business value in e-commerce environments.
