import joblib
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)["train"]

df = pd.read_csv("data/Iris.csv")
X = df.drop(columns=["Species"])
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params["test_size"], random_state=params["random_state"]
)

model = RandomForestClassifier(
    n_estimators=params["n_estimators"], random_state=params["random_state"]
)
model.fit(X_train, y_train)

joblib.dump(model, "models/model.pkl")
