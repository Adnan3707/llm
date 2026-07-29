from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
import pandas as pd

X,y = fetch_california_housing(return_X_y=True)
housing = fetch_california_housing()

df = pd.DataFrame(housing.data, columns=housing.feature_names)

print(df.head())
# mod = LinearRegression()
# mod.fit(X,y)
# LinearRegression()
# print(mod.predict(X))