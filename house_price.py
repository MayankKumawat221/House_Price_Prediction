import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
import joblib

housing = fetch_california_housing(as_frame=True)
data: pd.DataFrame = housing.frame

# print(data.head())
# print(data.shape)
# print(data.columns)
# print(data.dtypes)
# print(data.isna())
# print(data.duplicated())
# print(data.describe())

# print(data.describe().loc['mean'].idxmax())
# print(data.describe().loc['std'].idxmax())
# print((data.describe().loc['max']-data.describe().loc['min']).idxmax())

X = data.drop('MedHouseVal',axis=1)
y = data['MedHouseVal']
Scalar = StandardScaler()
X_Scale = Scalar.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(X_Scale,y,test_size=0.2,random_state=42)

# model = LinearRegression()
# model.fit(X_train,y_train)
# y_test_pred = model.predict(X_test)

# print('mae:',mean_absolute_error(y_test,y_test_pred))
# print('mse:',mean_squared_error(y_test,y_test_pred))
# print('rmse:',root_mean_squared_error(y_test,y_test_pred))
# r2_score_test = r2_score(y_test,y_test_pred)

# y_train_pred = model.predict(X_train)
# print('mae:', mean_absolute_error(y_train,y_train_pred))
# print('mse:',mean_squared_error(y_train,y_train_pred))
# print('rmse:',root_mean_squared_error(y_train,y_train_pred))
# r2_score_train = r2_score(y_train,y_train_pred)

# print('r2_score_train:',r2_score_train)
# print('r2_score_test:',r2_score_test)

# Train and test R^2 scores are approximately 0.6 and close to each other.
# Thhis indicates good generalization with no signigicant oberfitting.
# The moderate R^2 suggests that the model can still be improved.




# pca = PCA(n_components=2,random_state=42)
# X_train_pca = pca.fit_transform(X_train)
# X_test_pca = pca.transform(X_test)

# model.fit(X_train_pca,y_train)
# y_pred_pca = model.predict(X_test_pca)
# y_train_pred_pca = model.predict(X_train_pca)

# r2_score_train_pca = r2_score(y_train,y_train_pred)
# r2_score_test_pca = r2_score(y_test,y_pred_pca)

# print('r2_score_train:',r2_score_train_pca)
# print('r2_score_test:',r2_score_test_pca)

# PCA significantly reduced the model performance.
# Therefore, PCA is not suitable for this dataset/model.
# The original features provide better predictive performance.




# poly = PolynomialFeatures(degree=2)
# X_train_poly = poly.fit_transform(X_train)
# X_test_poly = poly.transform(X_test)

# model.fit(X_train_poly,y_train)
# y_pred_test_poly = model.predict(X_test_poly)
# y_pred_train_poly = model.predict(X_train_poly)

# r2_score_train_poly = r2_score(y_train,y_pred_train_poly)
# r2_score_test_poly = r2_score(y_test,y_pred_test_poly)

# print('r2_score_train_poly:',r2_score_train_poly)
# print('r2_score_test_poly:',r2_score_test_poly)

# poly = PolynomialFeatures(degree=2)
# r2_score_train_poly:0.6852
# r2_score_test_poly: 0.6456
# Improved test performance with reasonable generalization.

# Polynomail Degree 3:
# Train R%2 = 0.75
# Test R%2 = -16
# The model overfits the training data and performs poorly on unseen data.
# Therefore,Degree 3 is not suitable for the final model.




DecTreReg = DecisionTreeRegressor(random_state=42,max_depth=11)
DecTreReg.fit(X_train,y_train)
y_test_pred_DecTreReg = DecTreReg.predict(X_test)
y_train_pred_DecTreReg = DecTreReg.predict(X_train)

r2_score_test_DecTreReg = r2_score(y_test,y_test_pred_DecTreReg)
r2_score_train_DecTreReg = r2_score(y_train,y_train_pred_DecTreReg)

print('r2_score_train_DecTreReg:',r2_score_train_DecTreReg)
print('r2_score_test_DecTreReg:',r2_score_test_DecTreReg)

# Decision TreeRegressor:
# The model overfits the training data,achieving a veru high Training R^2
# while performing significantlu worse on tnseen test data.
# Therfore, the Decision Tre is not selected as the final model.



Ranfor = RandomForestRegressor(n_estimators=100,random_state=42,max_depth=12,min_samples_split=5,min_samples_leaf=2)
Ranfor.fit(X_train,y_train)
y_test_pred_Ranfor = Ranfor.predict(X_test)
y_train_pred_Ranfor = Ranfor.predict(X_train)

r2_score_test_Ranfor = r2_score(y_test,y_test_pred_Ranfor)
r2_score_train_Ranfor = r2_score(y_train,y_train_pred_Ranfor)

print('r2_score_train_Ranfor:',r2_score_train_Ranfor)
print('r2_score_test_Ranfor:',r2_score_test_Ranfor)

print('mae:',mean_absolute_error(y_test,y_test_pred_Ranfor))
print('mse:',mean_squared_error(y_test,y_test_pred_Ranfor))
print('rmse:',root_mean_squared_error(y_test,y_test_pred_Ranfor))

print(data.columns[Ranfor.feature_importances_.argmax()])
print(Ranfor.feature_importances_[Ranfor.feature_importances_.argmax()])

print(f'Predicted House Value: $ {Ranfor.predict([[5.0,20.0,5.0,1.0,3000,2.5,34.0,-118.0]])[0]*100000 :.2f}')


# final_test = {
#     'Linear Regression' : r2_score_test,
#     'Polynomial Regression' : r2_score_test_poly,
#     'Decision Tree' : r2_score_test_DecTreReg,
#     'Random Forest' : r2_score_test_Ranfor
# }
# final_train = {
#     'Linear Regression' : r2_score_train,
#     'Polynomial Regression' : r2_score_train_poly,
#     'Decision Tree' : r2_score_train_DecTreReg,
#     'Random Forest' : r2_score_train_Ranfor
# }

# print('final_test')
# outcome = sorted(final_test.items(),key=lambda x: x[1] ,reverse=True)
# for model,val in outcome:
#     print(model,':',val)

# print('final_train')
# outcome = sorted(final_train.items(),key=lambda x: x[1] ,reverse=True)
# for model,val in outcome:
#     print(model,':',val)

print('y_test:',y_test)
print('y_test_pred_Ranfor:',y_test_pred_Ranfor)

joblib.dump(Ranfor,'house_price_model.pkl')
model = joblib.load('house_price_model.pkl')

joblib.dump(Scalar,'Scalar.pkl')
load = joblib.load('Scalar.pkl')