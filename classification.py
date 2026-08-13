# Import libraries

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load the Iris dataset

iris = load_iris()


# Step 2: Prepare the dataset

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target


# Display the first five rows

print("Dataset:")
print(X.head())


# Step 3: Split the dataset into Training (80%) and Testing (20%)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Step 4: Create and train the Decision Tree model

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)


# Step 5: Make predictions

y_pred = model.predict(X_test)


# Step 6: Evaluate the model

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)