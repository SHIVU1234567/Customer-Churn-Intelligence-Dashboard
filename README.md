# 📊 Customer Churn Intelligence Dashboard
🚀 **Live Demo:** [Open Customer Churn Intelligence Dashboard](https://customer-churn-intelligence-dashboard-8rjh7ks8jds7mzpqwxisyk.streamlit.app/)

💻 **GitHub Repository:** [View Source Code](https://github.com/SHIVU1234567/Customer-Churn-Intelligence-Dashboard)
An interactive Machine Learning application built with **Python, Scikit-learn, and Streamlit** to analyze telecom customer behavior, predict customer churn probability, and support data-driven retention decisions.

## 🚀 Project Overview

Customer churn occurs when customers discontinue a company's products or services. Predicting customer churn helps businesses identify customers who may leave and take proactive steps to improve customer retention.

The **Customer Churn Intelligence Dashboard** is an interactive Data Science project that uses Machine Learning to estimate the probability of telecom customers leaving a service provider.

The application combines customer analytics, interactive visualizations, predictive modeling, and customer segmentation in one dashboard.

## ✨ Key Features

- **Executive Overview:** View important customer and business insights.
- **Customer Analytics:** Explore customer behavior and churn patterns.
- **Churn Prediction:** Predict whether a customer is likely to leave.
- **Risk Classification:** Categorize customers based on predicted churn probability.
- **Customer Segmentation:** Analyze different customer groups.
- **Reports & Downloads:** Generate and download analytical reports.
- **Interactive Visualizations:** Explore data through interactive charts.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |
| Joblib | Model serialization |

## 🧠 Machine Learning

The application uses a trained Scikit-learn Machine Learning pipeline saved using Joblib.

**Model file:** `app/models/churn_pipeline.pkl`

The model uses customer information such as:

- Gender and senior citizen status
- Customer tenure
- Contract type
- Internet and phone services
- Payment method
- Monthly charges
- Total charges

The model generates churn probabilities to help identify customers who may be at risk of leaving.

## 📂 Project Structure

```text
Customer-Churn-Intelligence-Dashboard/
│
├── app/
│   ├── app.py
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── models/
│       └── churn_pipeline.pkl
│
├── notebooks/
│   └── customer_churn.ipynb
│
├── screenshots/
│   ├── 01_executive_overview.png
│   ├── 02_customer_analytics.png
│   ├── 03_churn_prediction.png
│   ├── 04_customer_segmentation.png
│   ├── 05_reports_downloads.png
│   └── desktop.ini
│
├── .gitignore
└── README.md
```

**Note:** The dataset and virtual environment are excluded from GitHub. Download the dataset separately and place it in `app/data/` before running the application.

## 📊 Dataset

This project uses the **Telco Customer Churn Dataset**, which contains customer demographics, subscribed services, billing information, and churn status.

**Dataset filename:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset is not included in this repository. Download the CSV file separately and place it inside:

`app/data/`

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/SHIVU1234567/Customer-Churn-Intelligence-Dashboard.git
```

### 2. Navigate to the project directory

```bash
cd Customer-Churn-Intelligence-Dashboard
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r app/requirements.txt
```

### 6. Add the dataset

Download the Telco Customer Churn CSV file and place it inside:

```text
app/data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 7. Run the application

```bash
python -m streamlit run app/app.py
```

### 8. Open the dashboard

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## 📸 Dashboard Screenshots

### 1. Executive Overview

Displays key business metrics, customer statistics, churn rate, and overall insights.

![Executive Overview](screenshots/01_executive_overview.png)

### 2. Customer Analytics

Displays customer demographics, service information, contract distribution, and churn analysis.

![Customer Analytics](screenshots/02_customer_analytics.png)

### 3. Churn Prediction

Allows users to enter customer details and view predicted churn probability and risk classification.

![Churn Prediction](screenshots/03_churn_prediction.png)

### 4. Customer Segmentation

Provides insights into different customer groups and their behavior.

![Customer Segmentation](screenshots/04_customer_segmentation.png)

### 5. Reports & Downloads

Provides report generation and downloadable analytical outputs.

![Reports and Downloads](screenshots/05_reports_downloads.png)

## 🎯 Project Objectives

- Understand customer churn patterns using Exploratory Data Analysis (EDA).
- Apply Machine Learning to predict customer churn.
- Build an interactive dashboard for customer analytics.
- Visualize customer behavior and business insights.
- Demonstrate an end-to-end Data Science workflow.

## 🔮 Future Enhancements

- Deploy the dashboard using Streamlit Community Cloud.
- Experiment with advanced Machine Learning algorithms.
- Improve prediction performance through hyperparameter tuning.
- Add customer retention recommendations.
- Integrate real-time customer data.

## 👩‍💻 Author

**Shivali Dhumal**

B.Tech – Artificial Intelligence and Data Science

📧 **Email:** shivalidhumal@gmail.com

🐙 **GitHub:** [SHIVU1234567](https://github.com/SHIVU1234567)

## 🏷️ Project Information

**Category:** Data Science | Machine Learning | Predictive Analytics

**Application:** Interactive Web Dashboard

**Status:** Developed

---

⭐ If you find this project interesting, consider giving the repository a star!
