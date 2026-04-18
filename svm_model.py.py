from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target)

model = SVC(kernel='rbf', C=1, gamma=0.1)
model.fit(X_train, y_train)

print(model.score(X_test, y_test))