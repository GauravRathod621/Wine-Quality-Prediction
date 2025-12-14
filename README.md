Wine Quality Prediction using Machine Learning
📌 Project Overview

This project focuses on predicting the quality of wine based on its chemical characteristics. It demonstrates a real-world application of machine learning classification algorithms in the domain of viticulture.

The model predicts wine quality by analyzing features such as acidity, density, alcohol content, sulphates, and more.

🎯 Objective

To analyze wine chemical properties

To build and compare multiple classification models

To identify the best-performing model for wine quality prediction

🗂️ Dataset

Dataset Name: Wine Quality Dataset

File: WineQT.csv

Records: 1143 rows

Features: 11 chemical attributes

Target Variable: quality

Sample Features

Fixed acidity

Volatile acidity

Citric acid

Residual sugar

Chlorides

Free sulfur dioxide

Total sulfur dioxide

Density

pH

Sulphates

Alcohol

🛠️ Technologies & Libraries Used

Python

Pandas – Data manipulation

NumPy – Numerical operations

Matplotlib & Seaborn – Data visualization

Scikit-learn – Machine learning models & evaluation

🔍 Exploratory Data Analysis (EDA)

Checked dataset structure and summary statistics

Removed unnecessary Id column

Verified missing values (no missing data found)

Visualized wine quality distribution

Analyzed feature correlations using heatmap

🤖 Machine Learning Models Implemented
1️⃣ Random Forest Classifier

Ensemble learning method

Captures non-linear relationships

Achieved the highest accuracy among all models

2️⃣ Stochastic Gradient Descent (SGD) Classifier

Fast and efficient

Suitable for large datasets

3️⃣ Support Vector Classifier (SVC)

Effective in high-dimensional spaces

Provides strong classification boundaries

📊 Model Evaluation

Dataset split into 80% training and 20% testing

Evaluation metric: Accuracy Score

🔢 Model Comparison
Model	Accuracy
Random Forest	Best Performance
SGD Classifier	Moderate
SVC	Good

🏆 Best Model: Random Forest Classifier

📁 Project Structure
Wine-Quality-Prediction/
│
├── WineQT.csv
├── wine_quality.py
├── README.md
└── requirements.txt
▶️ How to Run the Project

Clone the repository

git clone <repository-link>

Install required libraries

pip install -r requirements.txt

Run the Python script

python wine_quality.py
📌 Results & Conclusion

The project successfully demonstrates how machine learning classifiers can be applied to predict wine quality. Among the three models tested, Random Forest Classifier delivered the best accuracy due to its ability to handle complex feature interactions.

🚀 Future Enhancements

Apply feature scaling (StandardScaler)

Perform hyperparameter tuning

Convert quality prediction into binary classification (Good / Bad)

Deploy model using Flask or Streamlit

👤 Author

Gaurav Rathod
Aspiring Data Scientist | Machine Learning Enthusiast

⭐ If you like this project, don’t forget to give it a star on GitHub!