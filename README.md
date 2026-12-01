# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries such as Pandas, Matplotlib and Scikit-learn.
2. Load the Employee.csv dataset and preprocess the data by encoding categorical variables.
3. Split the dataset into training and testing sets.
4. Create, train and evaluate the Decision Tree Classifier model to predict employee churn.

## Program:
```
/*
Program to implement the Decision Tree Classifier Model for Predicting Employee Churn.
Developed by: Jaden Samuel Abraham
RegisterNumber: 212225040138 
*/
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv('employee_churn.csv')

data = pd.get_dummies(data, drop_first=True)

X = data.drop('Churn_Yes', axis=1)
y = data['Churn_Yes']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(criterion='entropy', random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=X.columns,
          class_names=['No', 'Yes'], filled=True)
plt.title("Decision Tree Classifier for Employee Churn")
plt.show()
```

## Output:
<img width="1188" height="281" alt="image" src="https://github.com/user-attachments/assets/48cdcd1c-a276-4241-9915-e1eddf8cae2b" />
<img width="1400" height="712" alt="image" src="https://github.com/user-attachments/assets/0844c7bb-8af3-46cf-be22-178003aebb35" />



## Result:
Thus the program to implement the  Decision Tree Classifier Model for Predicting Employee Churn is written and verified using python programming.
