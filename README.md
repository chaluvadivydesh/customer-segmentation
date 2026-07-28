# Customer Segmentation using K-Means Clustering

## Overview
This project builds a complete customer segmentation application using the Mall Customers dataset and the K-Means clustering algorithm. It provides both a machine learning pipeline and a Flask-based web interface for predicting the segment of a new customer.

## Features
- Data loading and preprocessing
- Exploratory data analysis with visualizations
- K-Means clustering with elbow and silhouette analysis
- Model persistence with Joblib
- Flask web application with prediction form
- Interactive Plotly charts
- Cluster insights and recommendations

## Dataset
The project uses the Mall Customers dataset with the following columns:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

If the dataset is missing, the application automatically creates it in the data folder.

## Installation
```bash
pip install -r requirements.txt
python app.py
```

## Folder Structure
```text
Customer-Segmentation/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
├── model/
├── notebooks/
├── static/
├── templates/
├── src/
└── outputs/
```

## Screenshots
Placeholder for screenshots.

## Future Improvements
- Add real-time dashboard integration
- Deploy to cloud platforms
- Add more advanced clustering algorithms
- Integrate with a database

## License
This project is for educational and portfolio purposes.

## Author
Created as a professional machine learning portfolio project.
