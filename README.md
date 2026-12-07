
# Customer Churn Prediction System

A Machine Learning-based web application that predicts whether a telecom customer is likely to leave a service provider.

## Project Overview

The Customer Churn Prediction System uses a trained Machine Learning pipeline to analyze customer information and predict churn probability.

The application is developed using Python and Streamlit, providing an interactive interface for entering customer details and viewing prediction results.

## Features

- Customer information input form
- Machine Learning-based churn prediction
- Churn probability visualization
- Customer risk classification
- Monthly and total charges analysis
- Interactive dashboard

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── models/
│   └── churn_pipeline.pkl
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder:

```bash
cd Customer-Churn-Prediction
```

3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
python -m streamlit run app/app.py
```

## Machine Learning

The project uses a trained Scikit-learn pipeline to predict customer churn based on customer account details, service subscriptions, tenure, and billing information.

## Future Improvements

- Deploy the application online
- Add more Machine Learning models
- Improve prediction performance
- Add customer churn analysis reports

## Author

AI & Data Science Student

## Project Type

Machine Learning | Data Science | Streamlit Web Application
