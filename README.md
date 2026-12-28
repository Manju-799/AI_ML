
# AI-Based Student Performance Prediction System

## Project Overview
This project uses Machine Learning to predict student academic performance based on study hours, attendance percentage, and previous examination scores.

## Objective
To demonstrate how machine learning can help identify students who may need additional academic support.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Random Forest Classifier

## How It Works
1. Creates a sample student dataset.
2. Splits the dataset into training and testing sets.
3. Trains a Random Forest classification model.
4. Evaluates model accuracy.
5. Predicts student performance using input details.

## Input Features
- Daily study hours
- Attendance percentage
- Previous examination score

## Output
The model predicts whether a student is likely to pass or may need additional academic support.

## How to Run

Install the required libraries:

```bash
pip install pandas scikit-learn
```

Run the program:

```bash
python student_performance.py
```

## Dataset Note
This project uses a small, manually created sample dataset for demonstration and learning purposes. Predictions are not validated for real-world academic decisions.
