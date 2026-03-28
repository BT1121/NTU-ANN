# -*- coding: utf-8 -*-
"""
Created on Mon Nov  4 13:48:38 2024

@author: Tina
"""
import numpy as np
import matplotlib.pyplot as plt

#%% AR(1)參數設定
phi_1 = 0.75 
sigma_a =1 #假定at為標準常態分布
n = 500 #假定時間序列長度

#%% 生成AR(1)

#初始化X
X = np.zeros(n)
a = np.random.normal(0,sigma_a,n)
#生成時間序列
for t in range (1,n):
    X[t]=phi_1*X[t-1] + a[t]

# #%% 繪製時間序列圖
# plt.plot(X, label="AR(1)")
# plt.xlabel("t")
# plt.ylabel("$X_t$")
# plt.legend()
# plt.show()


#%% 計算樣本標準差，請自行作答並將此區程式碼&計算結果截圖至pdf中
sample_variance_X = np.var(X, ddof=1)  #計算變異數
calculated_sigma_a = np.sqrt(sample_variance_X * (1 - phi_1**2))  #請根據公式計算標準差
print(f"calculated_sigma_a: {calculated_sigma_a:.4f}")

#%% 準備訓練資料
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler # pip install scikit-learn
from sklearn.metrics import r2_score, mean_squared_error

#建立索引，劃分訓練測試集
index = int(n / 2)
train_data = X[:index]
test_data = X[index:]
#正規化
train_max = train_data.max()
train_min = train_data.min()
train_data_scaled = ((train_data - train_min) / (train_max - train_min)).reshape(-1, 1)
test_data_scaled = ((test_data - train_min) / (train_max - train_min)).reshape(-1, 1)


# 輸入資料為正規化後之t,t-1,t-2；輸出為 t+1
def create_sequences(scaled_data, timestep):
    X, y = [], []
    for i in range(timestep, len(scaled_data) ):
        X.append(scaled_data[i - timestep:i, 0])  # 取 t-2, t-1, t 的值
        y.append(scaled_data[i,0])  # 取 t+1 的值
    return np.array(X), np.array(y)

# 準備訓練、測試集
X_train, y_train = create_sequences(train_data_scaled, 3)
X_test, y_test = create_sequences(test_data_scaled, 3)

# Reshape for simple RNN (samples, timesteps, features)
X_train_RNN = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_RNN = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# #%% Simple RNN模型

# model = Sequential()
# model.add(SimpleRNN(10, input_shape=(X_train_RNN.shape[1], X_train_RNN.shape[2]),
#                     return_sequences=False))
# model.add(Dense(1))
# model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
# model.summary()
# #%% 訓練模型

# history = model.fit(X_train_RNN, y_train, epochs=200, batch_size=1, verbose=2) 


# #%% 預測
# train_predict = model.predict(X_train_RNN)
# test_predict = model.predict(X_test_RNN)
#%% 反正規化
# def denormalize(array, min, max):
#     return array * (max - min) + min
# train_predicted_denorm = denormalize(train_predict.reshape(-1), train_min, train_max)
# test_predicted_denorm = denormalize(test_predict.reshape(-1), train_min, train_max)
# y_train_denorm = denormalize(y_train.reshape(-1), train_min, train_max)
# y_test_denorm = denormalize(y_test.reshape(-1), train_min, train_max)

# #%%
# # 計算 R^2 和 RMSE
# train_rmse = np.sqrt(mean_squared_error(y_train_denorm, train_predicted_denorm))
# train_r2 = r2_score(y_train_denorm, train_predicted_denorm)

# test_rmse = np.sqrt(mean_squared_error(y_test_denorm, test_predicted_denorm))
# test_r2 = r2_score(y_test_denorm, test_predicted_denorm)

# print(f'Train R^2: {train_r2:.2f}, Train RMSE: {train_rmse:.2f}')
# print(f'Test R^2: {test_r2:.2f}, Test RMSE: {test_rmse:.2f}')
# #%% 繪製預測結果
# # 
# plt.figure(figsize=(14, 5))
# plt.plot(y_train_denorm, label='Actual')
# plt.plot(train_predicted_denorm, label='Predicted')
# plt.title('SimpleRNN Train')
# plt.xlabel('Time')
# plt.ylabel('Value')
# plt.legend()
# plt.show()

# # 
# plt.figure(figsize=(14, 5))
# plt.plot(y_test_denorm, label='Actual')
# plt.plot(test_predicted_denorm, label='Predicted')
# plt.title('SimpleRNN Test')
# plt.xlabel('Time Step')
# plt.ylabel('Value')
# plt.legend()
# plt.show()

 
#%% BPNN 模型
model = Sequential()
model.add(Dense(20, input_dim=X_train.shape[1], activation='relu'))  # 隱藏層
model.add(Dense(1))  # 輸出層
model.compile(optimizer=Adam(learning_rate=0.0001), loss='mse')
model.summary()
#%% 訓練模型
history = model.fit(X_train, y_train, epochs=100, batch_size=1, verbose=2)

#%% 預測+反正規化
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

def denormalize(array, min, max):
    return array * (max - min) + min
train_predicted_denorm = denormalize(train_predict.reshape(-1), train_min, train_max)
test_predicted_denorm = denormalize(test_predict.reshape(-1), train_min, train_max)
y_train_denorm = denormalize(y_train.reshape(-1), train_min, train_max)
y_test_denorm = denormalize(y_test.reshape(-1), train_min, train_max)

train_predicted_denorm = denormalize(train_predict.reshape(-1), train_min, train_max)
test_predicted_denorm = denormalize(test_predict.reshape(-1), train_min, train_max)
y_train_denorm = denormalize(y_train.reshape(-1), train_min, train_max)
y_test_denorm = denormalize(y_test.reshape(-1), train_min, train_max)

#%% 計算 R^2 和 RMSE
train_rmse = np.sqrt(mean_squared_error(y_train_denorm, train_predicted_denorm))
train_r2 = r2_score(y_train_denorm, train_predicted_denorm)

test_rmse = np.sqrt(mean_squared_error(y_test_denorm, test_predicted_denorm))
test_r2 = r2_score(y_test_denorm, test_predicted_denorm)

print(f'Train R^2: {train_r2:.2f}, Train RMSE: {train_rmse:.2f}')
print(f'Test R^2: {test_r2:.2f}, Test RMSE: {test_rmse:.2f}')

#%% 繪製 BPNN 預測結果
# 訓練集
plt.figure(figsize=(14, 5))
plt.plot(y_train_denorm, label='Actual')
plt.plot(train_predicted_denorm, label='Predicted')
plt.title('BPNN Train')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.show()

# 測試集
plt.figure(figsize=(14, 5))
plt.plot(y_test_denorm, label='Actual')
plt.plot(test_predicted_denorm, label='Predicted')
plt.title('BPNN Test')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.show()



