# 1. Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Suppress warnings for a cleaner output
warnings.filterwarnings('ignore')

# 2. Load the dataset
# Ensure the 'PROJECT.csv' file is in the same folder as your script
df = pd.read_csv('PROJECT.csv')

# 3. Initial Data Inspection
print("--- Dataset Overview ---")
print(df.head())
print("\n--- Dataset Info ---")
print(df.info())

# 4. Check for Missing Values
print("\n--- Missing Values Per Column ---")
print(df.isnull().sum())

# 5. Visualizing the Target Variable
# We want to see the balance of heart disease cases (0 to 4)
plt.figure(figsize=(8, 5))
sns.countplot(x='num', data=df, palette='viridis')
plt.title('Distribution of Heart Disease Severity')
plt.xlabel('Severity (0 = Healthy, 1-4 = Disease)')
plt.ylabel('Count')
plt.show()

# 6. Age Distribution vs Heart Disease
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='age', hue='num', multiple='stack', palette='magma', kde=True)
plt.title('Age Distribution by Heart Disease Severity')
plt.show()
# 1. Simplify the Target Variable
# Convert 0-4 into Binary (0 = No Disease, 1 = Disease)
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

# 2. Clean Impossible Values
# Replacing '0' in Blood Pressure and Cholesterol with NaN so we can impute them
df['trestbps'] = df['trestbps'].replace(0, np.nan)
df['chol'] = df['chol'].replace(0, np.nan)

# 3. Drop columns that don't help with prediction
# 'id' is just a serial number; 'dataset' is the source city; 'num' is the old target
df_cleaned = df.drop(columns=['id', 'dataset', 'num'])

# 4. Handle Missing Values (Imputation)
# Separate Numerical and Categorical columns
num_cols = df_cleaned.select_dtypes(include=['float64', 'int64']).columns.tolist()
cat_cols = df_cleaned.select_dtypes(include=['object', 'bool']).columns.tolist()

# Impute Numbers with Median (robust to outliers)
num_imputer = SimpleImputer(strategy='median')
df_cleaned[num_cols] = num_imputer.fit_transform(df_cleaned[num_cols])

# Impute Categories with Mode (most frequent)
cat_imputer = SimpleImputer(strategy='most_frequent')
df_cleaned[cat_cols] = cat_imputer.fit_transform(df_cleaned[cat_cols])

# 5. Label Encoding (Convert Text to Numbers)
# Models only understand numbers, so we convert "Male/Female" to 0/1, etc.
le = LabelEncoder()
for col in cat_cols:
    df_cleaned[col] = le.fit_transform(df_cleaned[col].astype(str))

print("--- Data Cleaning Complete ---")
print(f"Missing values remaining: {df_cleaned.isnull().sum().sum()}")
print("\nFirst 5 rows of cleaned data:")
print(df_cleaned.head())
# 1. Separate Features (X) and Target (y)
X = df_cleaned.drop('target', axis=1)
y = df_cleaned['target']

# 2. Split Data: 80% Training and 20% Testing
# random_state=42 ensures you get the same split every time you run it
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Feature Scaling (Standardization)
# This scales data to have a Mean = 0 and Standard Deviation = 1
scaler = StandardScaler()

# Fit and transform the training data
X_train_scaled = scaler.fit_transform(X_train)

# ONLY transform the test data (to avoid data leakage)
X_test_scaled = scaler.transform(X_test)

print("--- Data Splitting & Scaling Complete ---")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# 1. Initialize the Models
lr_model = LogisticRegression(random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Train the Models
# Logistic Regression needs scaled data
lr_model.fit(X_train_scaled, y_train)

# Random Forest can work with scaled or unscaled data (we'll use scaled for consistency)
rf_model.fit(X_train_scaled, y_train)

# 3. Make Predictions
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_rf = rf_model.predict(X_test_scaled)

# 4. Evaluate Performance
print("--- Logistic Regression Performance ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.2f}")
print(classification_report(y_test, y_pred_lr))

print("\n--- Random Forest Performance ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.2f}")
print(classification_report(y_test, y_pred_rf))

# 5. Visualizing the Confusion Matrix (for Random Forest)
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap='Blues')
plt.title('Random Forest Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

# 1. Calculate Feature Importance
importances = rf_model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# 2. Visualize Feature Importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, palette='viridis')
plt.title('Clinical Features Impacting Heart Disease Prediction')
plt.show()

# 3. Save the Model and Scaler using Pickle (Corrected Version)
# We use separate 'with' blocks to ensure each file is handled correctly
with open('heart_model.pkl', 'wb') as f1:
    pickle.dump(rf_model, f1)

with open('scaler.pkl', 'wb') as f2:
    pickle.dump(scaler, f2)

print("--- Step 5 Complete ---")
print("Successfully saved 'heart_model.pkl' and 'scaler.pkl' in your folder.")