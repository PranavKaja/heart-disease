import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Load the real heart disease dataset
print("Loading real Heart Disease dataset...")
df = pd.read_csv('Heart.csv')

# The target variable is named 'AHD' in this dataset
X = df.drop('AHD', axis=1)
y = df['AHD']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

print("Training Decision Tree...")
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_scaled, y_train)

print("Training KNN...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

print("Saving models...")
with open('modelrf.pkl', 'wb') as f:
    pickle.dump(rf, f)

with open('modeldt.pkl', 'wb') as f:
    pickle.dump(dt, f)

with open('modelknn.pkl', 'wb') as f:
    pickle.dump(knn, f)
    
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Training complete! Models saved successfully.")
