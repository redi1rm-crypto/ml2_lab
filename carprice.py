import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import LabelEncoder , StandardScaler
from sklearn.linear_model import Lasso,LinearRegression,Ridge,ElasticNet
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error


df = pd.read_csv('CarPrice_Assignment.csv')

# car_ID,symboling,CarName,fueltype,aspiration,doornumber,carbody,drivewheel,enginelocation
# wheelbase,carlength,carwidth,carheight,curbweight,enginetype,cylindernumber,enginesize
#fuelsystem,boreratio,stroke,compressionratio,horsepower,peakrpm,citympg,highwaympg,price

# catigoriel : fueltype(gas,diesel) , aspiration(std,turbo),doornumber(two,four)
# carbody(sedan,...),drivewheel(fwd,rwd,4wd),enginelocation(front,rear),enginetype(ohc,ohcf,...)
#cylindernumber(four,six,five,...),fuelsystem(mpfi,2bbi,..)
#ADE
# print(df.isnull().sum())
# print(df.info())
# print(df.describe())
# plt.boxplot(df['price'])
# plt.show()
# Q1 = df['price'].quantile(0.25)
# Q3 = df['price'].quantile(0.75)
# IRQ = Q3 - Q1 
# min = Q1 - 1.5*IRQ
# max = Q1 + 1.5*IRQ
# outlier = df[(df['price'] < min) | (df['price'] > max)]
# print(min,max)
# print(outlier)
# df_num = df.select_dtypes(include='number')
# matrice_corr = df_num.corr()
# print(matrice_corr)
# sns.heatmap(matrice_corr,annot=True)
# sns.pairplot(df_num)
# plt.scatter(df['enginesize'],df['price'])
# plt.xlabel("variable")
# plt.ylabel("price")
# plt.show()
# sns.histplot(df['price'])
# plt.show()
# print(df_num.skew())
# print(df['price'])
# log = wheelbase , enginesize , compressionratio , horsepower , price
# sns.histplot(df['price'])
# plt.show()
# sns.histplot(df['carheight'])
# plt.show()

#preparation des donnes , transformation les catigoriel 
le = LabelEncoder()
df['fueltype'] = le.fit_transform(df['fueltype'])
df['aspiration'] = le.fit_transform(df['aspiration'])
df['doornumber'] = le.fit_transform(df['doornumber'])
df['enginelocation'] = le.fit_transform(df['enginelocation'])
df = pd.get_dummies(df,columns=['carbody'],dtype=int)
df = pd.get_dummies(df,columns=['drivewheel'],dtype=int)
df = pd.get_dummies(df,columns=['enginetype'],dtype=int)
df = pd.get_dummies(df,columns=['fuelsystem'],dtype=int)
df['cylindernumber'] = df['cylindernumber'].map({'four':4,'five':5,'six':6,'eight':8,'two':2,'twelve':12,'three':3})
df = df.drop(columns=['car_ID'],axis=1)
df = df.drop(columns=['CarName'],axis=1)

# devise dataset
y = df['price']
X = df.drop(columns=['price'],axis=1)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

log_cols =  ["wheelbase" , "enginesize" , "compressionratio" , "horsepower" ]
for col in log_cols:
    X_train[col] = np.log1p(X_train[col])
    X_test[col] = np.log1p(X_test[col])
y_train = np.log1p(y_train)
y_test = np.log1p(y_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



#modeles ML

model = LinearRegression()
model.fit(X_train,y_train) 
y_pred = model.predict(X_test)
print(np.sqrt(mean_squared_error(y_test,y_pred)))
# RMSE = 0.20

model = Lasso()
alpha =  np.logspace(-4, 1, 50)
param_grid = {'alpha': alpha,'max_iter':[10000],'tol': [0.0001] }
grid_search = GridSearchCV(model,param_grid=param_grid,cv=5,scoring='neg_mean_squared_error',return_train_score=True,n_jobs=-1)
grid_search.fit(X_train,y_train)
print(f"Meilleur alpha : {grid_search.best_params_['alpha']}")
best_rmse = np.sqrt(-grid_search.best_score_)
print(f"Meilleur RMSE (validation croisée) : {best_rmse:.3f}\n")
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
y_predO = np.exp(y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
coefficients = best_model.coef_
print(f"{y_predO}\n {test_rmse} \n {coefficients} ")
#RMSE = 0.158  alpha = 0.006

model = Ridge()
param_grid= {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
grid = GridSearchCV(model,param_grid=param_grid,cv=5,scoring='neg_mean_squared_error')
grid.fit(X_train,y_train)
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
print(f"Meilleur alpha : {grid.best_params_['alpha']}")
print(np.sqrt(-grid.best_score_))
#RMSE = 0.15 alpha = 10.0


# yr = np.exp(y_test).tolist()
# yp = y_predO.tolist()
# res = [[]]
# for i in range(len(yr)):
#     res.append([yr[i],yp[i]])

# print(res)


