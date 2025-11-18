# DIABETES-PREDICTION-USING-MACHINE-LEARNING
# Diabetes Prediction using Logistic Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
           'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(url, names=columns)

# 2️⃣ Split data
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3️⃣ Scale data (important for Logistic Regression)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4️⃣ Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 5️⃣ Test accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 6️⃣ User input for diabetes prediction
print("\n🔍 Check your own diabetes prediction:")
print("(Enter values carefully)\n")

Pregnancies = int(input("Number of Pregnancies (0 if female): "))
Glucose = float(input("Glucose Level (mg/dL): "))
BloodPressure = float(input("Blood Pressure (mm Hg): "))
SkinThickness = float(input("Skin Thickness (mm): "))
Insulin = float(input("Insulin Level (mu U/ml): "))
BMI = float(input("BMI (weight/height²): "))
DiabetesPedigreeFunction = float(input("Diabetes Pedigree Function (0.1 - 2.5): "))
Age = int(input("Age: "))

# 7️⃣ Make prediction
user_data = [[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]]
user_data_scaled = scaler.transform(user_data)
prediction = model.predict(user_data_scaled)

# 8️⃣ Show result
if prediction[0] == 1:
    print("\n✅ The model predicts that you MAY HAVE diabetes.")
else:
    print("\n❌ The model predicts that you DO NOT have diabetes.")
