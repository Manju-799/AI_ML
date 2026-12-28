
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Generate sample student data
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 3,
                    5, 6, 7, 8, 9, 1, 4, 6, 8, 9],
    "attendance": [40, 45, 50, 55, 60, 70, 75, 90, 50, 60,
                   65, 80, 85, 95, 98, 35, 60, 75, 90, 95],
    "previous_score": [30, 35, 40, 45, 50, 60, 65, 85, 40, 45,
                       55, 70, 75, 90, 95, 25, 50, 65, 85, 92],
    "result": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
               1, 1, 1, 1, 1, 0, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate features and target
X = df[["study_hours", "attendance", "previous_score"]]
y = df["result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train machine learning model
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("STUDENT PERFORMANCE PREDICTION")
print("--------------------------------")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Get student details
hours = float(input("Enter daily study hours: "))
attendance = float(input("Enter attendance percentage: "))
score = float(input("Enter previous exam score: "))

# Predict performance
student = pd.DataFrame(
    [[hours, attendance, score]],
    columns=["study_hours", "attendance", "previous_score"]
)

result = model.predict(student)

print("\nPrediction:")
if result[0] == 1:
    print("Student is predicted to PASS.")
else:
    print("Student may need additional academic support.")
