import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("WineQT.csv")

print("First 5 rows:")
print(df.head())

print("\nShape:", df.shape)
print("\nInfo:")
print(df.info())

print("\nDescription:")
print(df.describe())

# Remove Id column if present
if "Id" in df.columns:
    df = df.drop(columns=["Id"])
    print("\n'Id' column removed")

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Drop missing values (if any)
df = df.dropna()

# Visualization
sns.countplot(x="quality", data=df)
plt.title("Wine Quality Distribution")
plt.show(block=False)
plt.pause(3)
plt.close()

print("Graph displayed successfully")

# Features & Target
X = df.drop("quality", axis=1)
y = df["quality"]

print("X shape:", X.shape)
print("y shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_acc)


from sklearn.linear_model import SGDClassifier

sgd = SGDClassifier(random_state=42)
sgd.fit(X_train, y_train)

sgd_pred = sgd.predict(X_test)
sgd_acc = accuracy_score(y_test, sgd_pred)

print("SGD Classifier Accuracy:", sgd_acc)



from sklearn.svm import SVC

svc = SVC()
svc.fit(X_train, y_train)

svc_pred = svc.predict(X_test)
svc_acc = accuracy_score(y_test, svc_pred)

print("SVC Accuracy:", svc_acc)


results = pd.DataFrame({
    "Model": ["Random Forest", "SGD Classifier", "SVC"],
    "Accuracy": [rf_acc, sgd_acc, svc_acc]
})

print("\nModel Comparison:")
print(results)

best_model = results.loc[results["Accuracy"].idxmax()]
print("\nBest Model:")
print(best_model)

