import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 500)
"""
Veri Kümesi Hakkında
Risk Değerlendirmesi ve Kredi Onay Modelleme için Sentetik Veri Kümesi

Bu sentetik veri kümesi, risk değerlendirme modellerinin geliştirilmesini
kolaylaştırmak amacıyla oluşturulmuş 20.000 kişisel ve finansal veri kaydı
içermektedir. Veri kümesi iki temel amaç için kullanılabilir:

1. Risk Skoru Regresyonu:
   Her bireyin kredi temerrüdü veya finansal istikrarsızlık olasılığıyla
   ilişkili sürekli bir risk skorunu tahmin etmek.

2. İkili Sınıflandırma:
   Bir kredi başvurusunun onaylanıp onaylanmayacağını (kabul/red) belirlemek.

Veri kümesi; demografik bilgiler, kredi geçmişi, istihdam durumu, gelir
seviyeleri, mevcut borçlar ve diğer ilgili finansal metrikler gibi geniş bir
özellik yelpazesi içerir.

Veri Kümesinde Bulunan Sütunlar:

- ApplicationDate: Kredi başvuru tarihi
- Age: Başvuranın yaşı
- AnnualIncome: Yıllık gelir
- CreditScore: Kredi notu
- EmploymentStatus: İstihdam durumu
- EducationLevel: En yüksek eğitim seviyesi
- Experience: İş deneyimi
- LoanAmount: Talep edilen kredi tutarı
- LoanDuration: Kredi geri ödeme süresi
- MaritalStatus: Medeni durum
- NumberOfDependents: Bakmakla yükümlü olunan kişi sayısı
- HomeOwnershipStatus: Ev sahipliği durumu
- MonthlyDebtPayments: Aylık borç ödemeleri
- CreditCardUtilizationRate: Kredi kartı kullanım oranı
- NumberOfOpenCreditLines: Açık kredi hesaplarının sayısı
- NumberOfCreditInquiries: Yapılan kredi sorgulaması sayısı
- DebtToIncomeRatio: Borcun gelire oranı
- BankruptcyHistory: İflas geçmişi
- LoanPurpose: Kredinin amacı
- PreviousLoanDefaults: Önceki kredi temerrütleri
- PaymentHistory: Ödeme geçmişi
- LengthOfCreditHistory: Kredi geçmişi süresi
- SavingsAccountBalance: Tasarruf hesabı bakiyesi
- CheckingAccountBalance: Vadesiz hesap bakiyesi
- TotalAssets: Toplam varlıklar
- TotalLiabilities: Toplam yükümlülükler
- MonthlyIncome: Aylık gelir
- UtilityBillsPaymentHistory: Fatura ödeme geçmişi
- JobTenure: İşte çalışma süresi
- NetWorth: Net değer
- BaseInterestRate: Temel faiz oranı
- InterestRate: Uygulanan faiz oranı
- MonthlyLoanPayment: Aylık kredi taksiti
- TotalDebtToIncomeRatio: Toplam borcun gelire oranı
- LoanApproved: Kredi onay durumu
- RiskScore: Risk değerlendirme skoru
"""

# 1. Exploratory Data Analysis
# 2. Data Preprocessing
# 3. Model & Prediction
# 4. Model Evaluation
# 5. Model Validation: Holdout
# 6. Model Validation: 10-Fold Cross Validation
# 7. Prediction for A New Observation

# 1. Exploratory Data Analysis

df = pd.read_csv("/Users/seydanurkayir/Downloads/Loan.csv")

df.head()
df.info()
df.isnull().sum()
df.describe().T

df["ApplicationDate"] = pd.to_datetime(df["ApplicationDate"], errors="coerce")
df["AppYear"] = df["ApplicationDate"].dt.year
df["AppMonth"] = df["ApplicationDate"].dt.month
df["AppDay"] = df["ApplicationDate"].dt.day
df["New_Age"] = pd.cut(x= df["Age"], bins = [17.99, 32, 40, 48, 80, 80.01] , labels = ["Very Young", "Young", "Middle Age", "Older Adult", "Old"])
df["New_RiskScore"] = pd.cut(x= df["RiskScore"],   bins=[28.79, 52, 84.01], labels = ["Low",  "High"])

del df["ApplicationDate"]


# Data Preprocessing & Feature Engineering

def grab_col_names(dataframe, cat_th=10, car_th=20):

    # cat_cols, cat_but_car
    cat_cols = [col for col in dataframe.columns if dataframe[col].dtypes == "O"]
    num_but_cat = [col for col in dataframe.columns if dataframe[col].nunique() < cat_th and
                   dataframe[col].dtypes != "O"]
    cat_but_car = [col for col in dataframe.columns if dataframe[col].nunique() > car_th and
                   dataframe[col].dtypes == "O"]
    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    # num_cols
    num_cols = [col for col in dataframe.columns if dataframe[col].dtypes != "O"]
    num_cols = [col for col in num_cols if col not in num_but_cat]

    return cat_cols, num_cols, cat_but_car
cat_cols, num_cols, cat_but_car = grab_col_names(df)

for col in num_cols:
    df[col] = df[col].astype(float)


def outlier_thresholds(dataframe, col, q1=0.25,q3=0.75):
    quartile1 = dataframe[col].quantile(q1)
    quartile3 = dataframe[col].quantile(q3)
    iqr = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * iqr
    low_limit = quartile1 - 1.5 * iqr
    return low_limit, up_limit

def check_outlier(dataframe, col ):
    low_limit, up_limit = outlier_thresholds(dataframe, col)

    if dataframe[(dataframe[col] < low_limit) | ( dataframe[col] > up_limit)].empty:
        return False
    else:
        return True

for col in num_cols:
    low_limit, up_limit = outlier_thresholds(df, col)
    print(col , ",",check_outlier(df, col))

def replace_with_thresholds(dataframe, variable):
    low_limit, up_limit = outlier_thresholds(dataframe, variable)
    dataframe.loc[(dataframe[variable] < low_limit), variable] = low_limit
    dataframe.loc[(dataframe[variable] > up_limit), variable] = up_limit

for col in num_cols:
    replace_with_thresholds(df, col)

cat_cols, num_cols, cat_but_car = grab_col_names(df)

cat_cols = [col for col in cat_cols if "LoanApproved" not in col]
num_cols = [col for col in num_cols if "RiskScore" not in col]

fig = sns.heatmap(df[num_cols].corr(), annot=True, linewidths=0.5, annot_kws={'size': 7}, linecolor='w', cmap='RdBu')
plt.show(block=True)

class_df = df.copy()
cat_cols_class, num_cols_class, cat_but_car_class = grab_col_names(class_df)
corr_c = class_df[num_cols_class].corrwith(class_df["LoanApproved"]).abs()
low_corr_features_class = corr_c[corr_c < 0.1].index
class_df.drop(columns = low_corr_features_class, inplace=True)

reg_df = df.copy()
cat_cols_reg, num_cols_reg, cat_but_car_reg = grab_col_names(reg_df)
corr_reg = reg_df[num_cols_reg].corrwith(reg_df["RiskScore"]).abs()
low_corr_features_reg = corr_reg[corr_reg < 0.1].index
reg_df.drop(columns = low_corr_features_reg, inplace=True)

###############################################################################################

binary_col_reg = [col for col in reg_df.columns if reg_df[col].dtypes == "category" and reg_df[col].nunique() == 2 ]
binary_col_class = [col for col in class_df.columns if class_df[col].dtypes == "category" and class_df[col].nunique() == 2 ]

for col in binary_col_reg:
    le = LabelEncoder()
    reg_df[col] = le.fit_transform(reg_df[col])
for col in binary_col_class:
    le = LabelEncoder()
    class_df[col] = le.fit_transform(class_df[col])

cat_cols_class, num_cols_class, cat_but_car_class = grab_col_names(class_df)
cat_cols_reg, num_cols_reg, cat_but_car_reg = grab_col_names(reg_df)

cat_cols_reg = [col for col in cat_cols_reg if "LoanApproved" not in col ]
cat_cols_class = [col for col in cat_cols_class if "LoanApproved" not in col]
num_cols_reg = [col for col in num_cols_reg if "RiskScore" not in col]
num_cols_class = [col for col in num_cols_class if "RiskScore" not in col]

class_df = pd.get_dummies(class_df, columns=cat_cols_class, drop_first=True)
reg_df = pd.get_dummies(reg_df, columns=cat_cols_reg, drop_first=True)

sc_class = StandardScaler()
sc_reg = StandardScaler()
class_df[num_cols_class] = sc_class.fit_transform(class_df[num_cols_class])
reg_df[num_cols_reg] = sc_reg.fit_transform(reg_df[num_cols_reg])

# 3. Model & Prediction

reg_df = reg_df.drop("LoanApproved", axis = 1)
class_df = class_df.drop("RiskScore", axis = 1)

######################## Regression Problems   ########################

y1 = reg_df[["RiskScore"]]
X1 = reg_df.drop("RiskScore", axis=1)

X1_train,X1_test,y1_train,y1_test = train_test_split(X1,y1, test_size = 0.2,random_state=17)

rg_model = LinearRegression()
rg_model.fit(X1_train, y1_train)

rg_model.predict(X1)

print('Coefficients: ', rg_model.coef_)
print('Intercept: ', rg_model.intercept_) #49.0030
# variance score: 1 means perfect prediction
print('Variance score: {}'.format(rg_model.score(X1_test, y1_test))) #Variance score: 0.7807532088268934

# Tahmin Başarısı
# amacımız mse değerini düşürmek

# MSE
y1_pred = rg_model.predict(X1)
mean_squared_error(y1, y1_pred)  # ort 50 olan bu veride mse değeri az çıkması iyi.
#Out[291]: 11.32139877819176
y1.mean() #50.76678
y1.std() # 7.778262      43-57 arasında değişiyor gözüküyor. hata oranı küçük bu da iyi.

print("RMSE:", np.sqrt(mean_squared_error(y1, y1_pred))) #RMSE: 3.6377
print("MAE:", mean_absolute_error(y1, y1_pred)) #MAE: 2.8235
print("R2:", rg_model.score(X1, y1)) #R2: 0.7807

#R2  veri setindeki bağımsız değişkenlerin bağımlı değişkeni açıklama yüzdesidir.

#Train rmse
y_pred_train = rg_model.predict(X1_train)

print("Train-RMSE:", np.sqrt(mean_squared_error(y1, y_pred_train))) #RMSE: 3.6377
print("Train-MAE:", mean_absolute_error(y1_train, y_pred_train)) #MAE: 2.8235
print("Train-R2:", rg_model.score(X1_train, y1_train)) #R2: 0.7807

#test rmse
y_pred_test = rg_model.predict(X1_test)

print("Test-RMSE:", np.sqrt(mean_squared_error(y1_test, y_pred_test))) #RMSE: 3.6377
print("Test-MAE:", mean_absolute_error(y1_test, y_pred_test)) #MAE: 2.8235
print("Test-R2:", rg_model.score(X1_test, y1_test)) #R2: 0.7807

#10 katlı cv rmse

cv_rmse = np.mean(np.sqrt(-cross_val_score(rg_model, X1, y1, cv=10, scoring="neg_mean_squared_error")))
print("cv_rmse:",cv_rmse) #cv_rmse: 3.6096

########################   Classification Problems    ########################

y = class_df["LoanApproved"]
X = class_df.drop("LoanApproved", axis = 1)

X_train,X_test,y_train,y_test = train_test_split(X,y, test_size = 0.2,random_state=17)

log_model = LogisticRegression()
log_model.fit(X,y)

log_model.intercept_
log_model.coef_

y2_pred = log_model.predict(X)
y2_pred[0:10]

class_df["log_predict"] = log_model.predict(X)

log_model = LogisticRegression().fit(X_train, y_train)

y_pred = log_model.predict(X_test)
y_prob = log_model.predict_proba(X_test)[:, 1]

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

print(classification_report(y_test, y_pred))
# AUC
roc_auc_score(y_test, y_prob) #0.9944

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,6))
sns.heatmap (cm, annot=True, fmt='d', cmap="Greens")
plt.title('Confusion Matrix')
plt.ylabel ('True label')
plt.xlabel("Predicted label")
plt.show()

log_model = LogisticRegression().fit(X, y)

cv_results = cross_validate(log_model, X, y, cv=10, scoring=["accuracy","precision","recall","f1"])
cv_results["test_accuracy"].mean() #Out[345]: np.float64(0.96655) # 10 katlı çapraz doğrulama ile başarı metriği
cv_results["test_f1"].mean() # Out[197]: np.float64(0.9297)
cv_results["test_recall"].mean() #Out[198]: np.float64(0.9251)

#Bu sonuçlar çok tutarlı ve güçlü. 10 katlı CV ile model overfitting yapmıyor.

#### KNN MODEL

X_scaled = StandardScaler().fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns)

knn_model = KNeighborsClassifier().fit(X, y)

y_pred = knn_model.predict(X)
y_prob = knn_model.predict_proba(X)[:, 1]

print(classification_report(y, y_pred))
# acc 0.96
# f1 0.92

roc_auc_score(y, y_prob) #0.9936

cv_results = cross_validate(knn_model, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[223]: np.float64(0.95375)
cv_results['test_f1'].mean() #Out[224]: np.float64(0.8983)
cv_results['test_roc_auc'].mean() #Out[225]: np.float64(0.9588)

knn_model = KNeighborsClassifier()
knn_model.get_params()

knn_params = {"n_neighbors": range(2, 50)}
knn_gs_best = GridSearchCV(knn_model, knn_params, cv=5, n_jobs=-1,verbose=1).fit(X, y)
knn_gs_best.best_params_

knn_final = knn_model.set_params(**knn_gs_best.best_params_).fit(X, y)

cv_results =cross_validate(knn_final, X, y, cv=10, scoring=["accuracy","f1","roc_auc"])
cv_results["test_accuracy"].mean() #Out[42]: np.float64(0.9549999999999998)
cv_results["test_f1"].mean() #Out[43]: np.float64(0.9006348534343832)
cv_results["test_roc_auc"].mean() #Out[44]: np.float64(0.965599656914762)

class_df["knn_predict"] = knn_final.predict(X)

# CART model

cart_model = DecisionTreeClassifier().fit(X, y)

y_pred = cart_model.predict(X)
y_prob = cart_model.predict_proba(X)[:,1]
print(classification_report(y,y_pred))
roc_auc_score(y,y_prob)
#Overfitting

## HOLDOUT yöntemi

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2)
cart_model = DecisionTreeClassifier().fit(X_train, y_train)

# Train Hatası
y_pred = cart_model.predict(X_train)
y_prob = cart_model.predict_proba(X_train)[:,1]
print(classification_report(y_train,y_pred))
roc_auc_score(y_train,y_prob)
#--> overfitting

# test hatası bakalım overfitting azaltmak için ;

y_pred_test = cart_model.predict(X_test)
y_prob_test = cart_model.predict_proba(X_test)[:,1]
print(classification_report(y_test,y_pred_test))
roc_auc_score(y_test,y_prob_test)   #Out[258]: 0.92474574231209

#acc = 0.95
#f1 = 0.89

## overfitting azaldı.

#Model başarılı çıktı. emin oolmak için 10 katlı çapraz doğrulama ypamak laızm

cv_results = cross_validate(cart_model, X, y, cv=10, scoring=["accuracy","f1","roc_auc"])
cv_results["test_accuracy"].mean()  #Out[266]: np.float64(0.9282899174860649)
cv_results["test_f1"].mean() #Out[267]: np.float64(0.9828036771699867)
cv_results["test_roc_auc"].mean() #Out[268]: np.float64(0.9658999999999999)

#Bu sonuç, train/test split’ten bağımsız olarak modelin güvenilir olduğunu gösteriyor.

# hiperparametre optimizasyonu

cart_model.get_params()
cart_params = {
    'max_depth': [3, 5, 7, 10, None],         # Ağacın maksimum derinliği
    'min_samples_leaf': [10, 20, 50, 100],    # Yaprak başına minimum örnek sayısı
    'min_samples_split': [2, 5, 10, 20]       # Bölünme için minimum örnek sayısı
}

cart_best_grid = GridSearchCV(cart_model,cart_params,cv=5,n_jobs=-1,verbose=1).fit(X, y)

cart_best_grid.best_params_

cart_final = cart_model.set_params(**cart_best_grid.best_params_, random_state=17).fit(X, y)

cv_results = cross_validate(cart_final, X, y, cv=10, scoring=["accuracy","f1","roc_auc"])
cv_results["test_accuracy"].mean() #Out[276]: np.float64(0.9666)
cv_results["test_f1"].mean() #Out[277]: np.float64(0.9297321769311117)
cv_results["test_roc_auc"].mean() #Out[278]: np.float64(0.9785856943352448)

class_df["cart_predict"] = cart_final.predict(X)

## RANDOM FORESTS

rf_model = RandomForestClassifier(random_state=17)
rf_model.get_params()

cv_results = cross_validate(rf_model,X,y,cv=5, scoring=["accuracy","f1","roc_auc"])
cv_results["test_accuracy"].mean() #Out[303]: np.float64(0.96595)
cv_results["test_f1"].mean() #Out[304]: np.float64(0.9283764035114146)
cv_results["test_roc_auc"].mean() #Out[305]: np.float64(0.988667087734153)

rf_params = {
    "n_estimators": [200, 500],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", "log2"]
}

rf_best_grid = GridSearchCV(rf_model,rf_params,cv=3,n_jobs=-1,verbose=1).fit(X, y)

rf_best_grid.best_params_

rf_final = rf_model.set_params(**rf_best_grid.best_params_, random_state=17).fit(X,y)

cv_results = cross_validate(rf_final,X,y,cv=5, scoring=["accuracy","f1","roc_auc"])

cv_results["test_accuracy"].mean() #Out[311]: np.float64(0.96675)
cv_results["test_f1"].mean() #Out[312]: np.float64(0.9300632769305182)
cv_results["test_roc_auc"].mean() #Out[313]: np.float64(0.9894143908862485)

class_df["rf_predict"] = rf_final.predict(X)

### GBM MODEL

gbm_model = GradientBoostingClassifier(random_state=17)

gbm_model.get_params()

cv_results = cross_validate(gbm_model, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[328]: np.float64(0.9661500000000001)
cv_results['test_f1'].mean() #Out[329]: np.float64(0.9288690259875118)
cv_results['test_roc_auc'].mean() #Out[330]: np.float64(0.9910617773354813)

gbm_params = {"learning_rate": [0.01, 0.1],
              "max_depth": [3, 8, 10],
              "n_estimators": [100, 500],
              "subsample": [1, 0.5, 0.7]}

gbm_best_grid = GridSearchCV(gbm_model, gbm_params, cv=3, n_jobs=-1, verbose=1).fit(X, y)

gbm_best_grid.best_params_
#Out[149]: {'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 500, 'subsample': 0.7}

gbm_final = gbm_model.set_params(**gbm_best_grid.best_params_, random_state=17 ).fit(X, y)

cv_results = cross_validate(gbm_final, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[152]: np.float64(0.9619500000000001)
cv_results['test_f1'].mean() #Out[153]: np.float64(0.9193748152067789)
cv_results['test_roc_auc'].mean() #Out[154]: np.float64(0.9932786357963261)

class_df["gbm_predict"] = gbm_final.predict(X)

# XGBOOST MODEL

xgboost_model = XGBClassifier(random_state=17)
xgboost_model.get_params()

cv_results = cross_validate(xgboost_model, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[161]: np.float64(0.9548)
cv_results['test_f1'].mean() #Out[162]: np.float64(0.9042030292586087)
cv_results['test_roc_auc'].mean() #Out[163]: np.float64(0.9908943583371362)

xgboost_params = {"learning_rate": [0.1, 0.01],
                  "max_depth": [5, 8],
                  "n_estimators": [100, 500, 1000],
                  "colsample_bytree": [0.7, 1]}

xgboost_best_grid = GridSearchCV(xgboost_model, xgboost_params, cv=3, n_jobs=-1, verbose=1).fit(X, y)

xgboost_final = xgboost_model.set_params(**xgboost_best_grid.best_params_,random_state=17).fit(X, y)

cv_results = cross_validate(xgboost_final, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[168]: np.float64(0.96025)
cv_results['test_f1'].mean() #Out[169]: np.float64(0.9161669943777204)
cv_results['test_roc_auc'].mean() #Out[169]: np.float64(0.9161669943777204)

class_df["xgboost_predict"] = xgboost_final.predict(X)

lgbm_model = LGBMClassifier(random_state=17)
lgbm_model.get_params()

cv_results = cross_validate(lgbm_model, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[174]: np.float64(0.9551999999999999)
cv_results['test_f1'].mean() #Out[175]: np.float64(0.905044685299535)
cv_results['test_roc_auc'].mean() #Out[176]: np.float64(0.9910843885220393)

lgbm_params = {"learning_rate": [0.01, 0.1],
               "n_estimators": [100, 300, 500, 1000],
               "colsample_bytree": [0.5, 0.7, 1]}

lgbm_best_grid = GridSearchCV(lgbm_model, lgbm_params, cv=3, n_jobs=-1, verbose=1).fit(X, y)

lgbm_best_grid.best_params_  # {'colsample_bytree': 0.7, 'learning_rate': 0.1, 'n_estimators': 300}


lgbm_final = lgbm_model.set_params(**lgbm_best_grid.best_params_,random_state=17).fit(X, y)

cv_results = cross_validate(lgbm_final, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[182]: np.float64(0.9575000000000001)
cv_results['test_f1'].mean() #Out[183]: np.float64(0.9099213742087849)
cv_results['test_roc_auc'].mean() #Out[184]: np.float64(0.9922067693356572)

class_df["lgbm_predict"] = lgbm_final.predict(X)

def plot_importance(model, features, num=len(X), save=False):
    feature_imp = pd.DataFrame({'Value': model.feature_importances_, 'Feature': features.columns})
    plt.figure(figsize=(10, 10))
    sns.set(font_scale=1)
    sns.barplot(x="Value", y="Feature", data=feature_imp.sort_values(by="Value",
                                                                     ascending=False)[0:num])
    plt.title('Features')
    plt.tight_layout()
    plt.show()
    if save:
        plt.savefig('importances.png')

plot_importance(lgbm_final, X)

# Hiperparametre yeni değerlerle
lgbm_params = {"learning_rate": [0.01, 0.02, 0.05, 0.1],
               "n_estimators": [200, 300, 350, 400],
               "colsample_bytree": [0.9, 0.8, 1]}

lgbm_best_grid = GridSearchCV(lgbm_model, lgbm_params, cv=3, n_jobs=-1, verbose=1).fit(X, y)

lgbm_final = lgbm_model.set_params(**lgbm_best_grid.best_params_,random_state=17).fit(X, y)

cv_results = cross_validate(lgbm_final, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[250]: np.float64(0.968)
cv_results['test_f1'].mean() #Out[251]: np.float64(0.9334162255330778)
cv_results['test_roc_auc'].mean() #Out[252]: np.float64(0.9940806800125358)

# CatBoost

catboost_model = CatBoostClassifier(random_state=17, verbose=False)

cv_results = cross_validate(catboost_model, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean() #Out[187]: np.float64(0.962)
cv_results['test_f1'].mean() #Out[188]: np.float64(0.9192749325467953)
cv_results['test_roc_auc'].mean() #Out[189]: np.float64(0.993530726471995)

catboost_model.get_params()

catboost_params = {"iterations": [200, 500],
                   "learning_rate": [0.01, 0.1],
                   "depth": [3, 6]}


catboost_best_grid = GridSearchCV(catboost_model, catboost_params, cv=3, n_jobs=-1, verbose=1).fit(X, y)

catboost_final = catboost_model.set_params(**catboost_best_grid.best_params_,random_state=17).fit(X, y)

cv_results = cross_validate(catboost_final, X, y, cv=5, scoring=["accuracy", "f1", "roc_auc"])
cv_results['test_accuracy'].mean()#Out[199]: np.float64(0.9625)
cv_results['test_f1'].mean() #Out[200]: np.float64(0.9203814061773994)
cv_results['test_roc_auc'].mean() #Out[201]: np.float64(0.993684881157253)

class_df["catboost_predict"] = catboost_final.predict(X)

y_true = class_df["LoanApproved"]
y_pred = class_df["catboost_predict"]

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,6))
sns.heatmap (cm, annot=True, fmt='d', cmap="Greens")
plt.title('Confusion Matrix')
plt.ylabel ('True label')
plt.xlabel("Predicted label")
plt.show()


# Feature Importance
def plot_importance(model, features, model_name="", num=len(X), save=False):
    feature_imp = pd.DataFrame({'Value': model.feature_importances_, 'Feature': features.columns})
    plt.figure(figsize=(10, 10))
    sns.set(font_scale=1)
    sns.barplot(
        x="Value",
        y="Feature",
        data=feature_imp.sort_values(by="Value", ascending=False)[0:num]
    )
    plt.title(f'{model_name} Feature Importances', fontsize=16)
    plt.tight_layout()
    plt.show()
    if save:
        plt.savefig(f'{model_name}_importances.png')


plot_importance(cart_final, X, model_name="CART",save=False)
plot_importance(rf_final, X, model_name="RandomForest",save=True)
plot_importance(gbm_final, X, model_name="GBM",save=True)
plot_importance(xgboost_final, X, model_name="XGBoost",save=True)
plot_importance(lgbm_final, X, model_name="LightGBM",save=True)
plot_importance(catboost_final, X, model_name="CatBoost",save=True)

models = {
    "CART":cart_final,
    "RF": rf_final,
    "GBM": gbm_final,
    "XGBoost": xgboost_final,
    "LightGBM": lgbm_final,
    "CatBoost": catboost_final
}

results = []
for name, model in models.items():
    cv = cross_validate(
        model, X, y,
        cv=5,
        scoring=["accuracy", "f1", "roc_auc"]
    )
    results.append({
        "Model": name,
        "Accuracy": cv["test_accuracy"].mean(),
        "F1": cv["test_f1"].mean(),
        "ROC_AUC": cv["test_roc_auc"].mean()
    })

results_df = pd.DataFrame(results)
results_df.sort_values("ROC_AUC", ascending=False)

models_predict = class_df[["LoanApproved", "log_predict",  "knn_predict" , "cart_predict",
          "rf_predict",  "gbm_predict",  "xgboost_predict",  "lgbm_predict",  "catboost_predict"]].head(10).T

metrics_df = results_df.set_index("Model")
metrics_df

models_predict.rename(index={
    "rf_predict": "RF",
    "gbm_predict": "GBM",
    "xgboost_predict": "XGBoost",
    "lgbm_predict": "LightGBM",
    "catboost_predict": "CatBoost",
    "log_predict": "Logistic",
    "knn_predict": "KNN",
    "cart_predict": "CART",
}, inplace=True)

models_predict["Accuracy"] = None
models_predict["F1"] = None
models_predict["ROC_AUC"] = None

for model in metrics_df.index:
    models_predict.loc[model, "Accuracy"] = metrics_df.loc[model, "Accuracy"]
    models_predict.loc[model, "F1"] = metrics_df.loc[model, "F1"]
    models_predict.loc[model, "ROC_AUC"] = metrics_df.loc[model, "ROC_AUC"]

models_predict.sort_values("ROC_AUC", ascending=False)

plot_importance(lgbm_final, X, model_name="LightGBM", num=20)
plot_importance(catboost_final, X, model_name="CatBoost", num=20)
plot_importance(xgboost_final, X, model_name="XGBoost", num=20)


