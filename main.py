import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
pf=pd.read_csv("students.csv")
print(pf.head())
print(pf.info())
print(pf.isnull().sum())
print(pf.describe())
x=pf.drop("result",axis=1)
y=pf["result"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)
num_feature=["hours","sleep","marks","attendance"]
cat_feature=["study_type","internet"]
num_pipeline=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="mean")),
    ("scaler",StandardScaler())
])
cat_pipeline=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(sparse_output=False))
])
preprocessor=ColumnTransformer(transformers=[
    ("num",num_pipeline,num_feature),
    ("cat",cat_pipeline,cat_feature)
])
X_train_processed = preprocessor.fit_transform(x_train)
X_test_processed = preprocessor.transform(x_test)
print("Processed Train Shape:", X_train_processed.shape)
print("Processed Test Shape:", X_test_processed.shape)
model_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", LogisticRegression())
])
model_pipeline.fit(x_train, y_train)
predictions = model_pipeline.predict(x_test)
accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)
report = classification_report(y_test, predictions)
print("Actual:", y_test.values)
print("Predicted:", predictions)
print("Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)
print("Classification Report:\n", report)
