# Customer Churn Intelligence Dashboard

An interactive Machine Learning web application that predicts telecom customer churn using Python, Scikit-learn and Streamlit.

## Project Overview

Customer churn occurs when customers stop using a company's services. This project uses Machine Learning to estimate the probability that a telecom customer will leave a service provider.

The application provides an interactive dashboard for customer analytics, churn prediction, segmentation and reports.

## Features

- Interactive executive dashboard
- Customer churn analytics and visualizations
- Machine Learning-based churn prediction
- Churn probability and risk classification
- Customer segmentation
- Reports and data downloads

## Technologies Used

- Python
- Streamlit
- Pandas and NumPy
- Plotly and Matplotlib
- Scikit-learn
- Joblib

## Project Structure

```text
customer_churn_dashboard_upgrade/
├── app/
│   ├── app.py
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── models/
│       └── churn_pipeline.pkl
├── notebooks/
├── .gitignore
└── README.md
```

## Dataset

This project uses the Telco Customer Churn dataset.

The CSV dataset is not included in this repository. Download the dataset and place it here:

```text
app/data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd customer_churn_dashboard_upgrade
```

3. Install the required packages:

```bash
python -m pip install -r app/requirements.txt
```

4. Run the Streamlit application:

```bash
python -m streamlit run app/app.py
```

5. Open the local URL displayed in your terminal.

## Machine Learning

The application uses a trained Scikit-learn pipeline saved as a Pickle file.

Model location:

```text
app/models/churn_pipeline.pkl
```

The model analyzes customer details such as tenure, contract type, internet service and billing information to estimate churn probability.

## Future Improvements

- Deploy the dashboard online
- Improve model performance
- Add more machine learning algorithms
- Enhance customer retention recommendations

## Author

AI & Data Science Graduate

## Project Category

Machine Learning | Data Science | Streamlit Web Application
