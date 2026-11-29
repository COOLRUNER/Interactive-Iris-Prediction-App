import joblib
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

iris = datasets.load_iris()
X, y = iris.data, iris.target
print(X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 28)
print("Train size: ", len(X_train), len(y_train))
print("Test size: ", len(X_test), len(y_test))

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Accuracy score:", acc)
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, "model.joblib")

loaded_model = joblib.load("model.joblib")
loaded_acc = accuracy_score(y_test, loaded_model.predict(X_test))
print("Original model accuracy:", acc)
print("Loaded model accuracy:", loaded_acc)
