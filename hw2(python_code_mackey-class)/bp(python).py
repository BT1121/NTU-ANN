# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 12:58:10 2019

@author: steve
"""

import pandas as pd #與Panel、DataFrame 與 Series 相呼應
import numpy as np

#read input & output data
x_data=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\test_X.txt")
x_data=pd.read_csv(x_data, sep="\t",header=0)
y_data=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\Y_data.txt")
y_data=(pd.read_csv(y_data, sep="\t",header=0)).iloc[:,1]

#%%
#data normalization
train_index =  [i for i in range(0,int(300))]
val_index =  [i for i in range(300,int(400))] 
test_index =  [i for i in range(400,int(500))]

#input data normalization
data_in_max=x_data.iloc[:,1:].max()
data_in_min=x_data.iloc[:,1:].min()
train_in_norm = (x_data.iloc[train_index,1:]-data_in_min)/(data_in_max-data_in_min)
train_in_norm = np.asarray(train_in_norm)
val_in_norm = (x_data.iloc[val_index,1:].reset_index(drop=True)-data_in_min)/(data_in_max-data_in_min)
val_in_norm = np.asarray(val_in_norm)
test_in_norm = (x_data.iloc[test_index,1:].reset_index(drop=True)-data_in_min)/(data_in_max-data_in_min)
test_in_norm = np.asarray(test_in_norm)

#output data normalization
data_real_out_max=y_data.max()
data_real_out_min=y_data.min()
train_real_out_norm=(y_data.iloc[train_index]-data_real_out_min)/(data_real_out_max-data_real_out_min)
train_real_out_norm=np.asarray(train_real_out_norm)
val_real_out_norm=(y_data.iloc[val_index].reset_index(drop=True)-data_real_out_min)/(data_real_out_max-data_real_out_min)
val_real_out_norm=np.asarray(val_real_out_norm)
test_real_out_norm=(y_data.iloc[test_index].reset_index(drop=True)-data_real_out_min)/(data_real_out_max-data_real_out_min)
test_real_out_norm=np.asarray(test_real_out_norm)
#%%
#build model
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Dense, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from keras.optimizers import Adam

# 因為Keras版本可能不同，若程式碼錯誤可執行下面那行(下面設定adam時也要記得改成下面那行)
# from keras.optimizers import adam_v2

model=Sequential()
model.add(Dense(20))
model.add(Activation('relu'))
# model.add(Dense(10))
# model.add(Activation('relu'))
model.add(Dense(1))
learning_rate=1e-4 #設定學習速率
adam = Adam(learning_rate=learning_rate) #設定的優化器
# adam = adam_v2.Adam(lr=learning_rate) #設定的優化器
model.compile(optimizer=adam,loss="mse") #執行設定好的優化器和誤差函數
earlystopper = EarlyStopping(monitor='val_loss', patience=10, verbose=0) #設定early stopping的參數 
checkpoint =ModelCheckpoint(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\BP_model_1.keras",save_best_only=True) #設定儲存路徑
#save_best_only=True: 每次迭代儲存模式，我設定了最終只儲存最佳的模式(當驗證誤差最小的時候)
callback_list=[earlystopper,checkpoint]  
model.fit(train_in_norm,train_real_out_norm,epochs=100, batch_size=8,validation_data=[val_in_norm,val_real_out_norm],callbacks=callback_list) 
# 執行模式訓練并且把設定好的early stopping以及儲存模式參數套用到訓練中
# more details reference: https://keras.io/

#%%
#model forecasting result
model=load_model(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\BP_model_1.keras") #把儲存好的最佳模式讀入
batch_size=8
pred_train=model.predict(train_in_norm)*(data_real_out_max-data_real_out_min)+data_real_out_min #針對訓練資料做預測及反正規化
pred_val=model.predict(val_in_norm)*(data_real_out_max-data_real_out_min)+data_real_out_min #針對驗證資料做預測及反正規化
pred_test=model.predict(test_in_norm)*(data_real_out_max-data_real_out_min)+data_real_out_min #針對測試資料做預測及反正規化

#%%
#define error function & calculate model's output error
def np_RMSE(output,output_pred):
    rmse=0
    for i in range(0,len(output)):
        rmse=rmse+np.square(output[i]-output_pred[i])
    rmse=np.sqrt(rmse/len(output))
    return rmse

def np_R2(output,output_pred):
    return np.square(np.corrcoef(output.reshape(np.size(output)),output_pred.reshape(np.size(output_pred)), False)[1,0])

rmse=[];r2=[];r2_rmse={}
rmse.append(np_RMSE(np.asarray(y_data.iloc[train_index]),pred_train))
rmse.append(np_RMSE(np.asarray(y_data.iloc[val_index].reset_index(drop=True)),pred_val))
rmse.append(np_RMSE(np.asarray(y_data.iloc[test_index].reset_index(drop=True)),pred_test))
r2.append(np_R2(np.asarray(y_data.iloc[train_index]),pred_train))
r2.append(np_R2(np.asarray(y_data.iloc[val_index].reset_index(drop=True)),pred_val))
r2.append(np_R2(np.asarray(y_data.iloc[test_index].reset_index(drop=True)),pred_test))

rmse=np.asarray(rmse).reshape(1,3)
rmse=pd.DataFrame(rmse,columns=['train','val','test'])
r2=np.asarray(r2).reshape(1,3)
r2=pd.DataFrame(r2,columns=['train','val','test'])

r2_rmse['r2']=r2
r2_rmse['rmse']=rmse

#%%
import matplotlib.pyplot as plot

plot1 = plot.figure(1)
plot.scatter(y_data.iloc[train_index],pred_train)
plot.title("train R2=%s"%r2.iloc[0,0])
plot1 = plot.figure(2)
plot.plot(y_data.iloc[train_index])
plot.plot(pred_train)
plot.title("train RMSE=%s"%rmse.iloc[0,0])

plot1 = plot.figure(3)
plot.scatter(y_data.iloc[val_index].reset_index(drop=True),pred_val)
plot.title("val R2=%s"%r2.iloc[0,0])
plot1 = plot.figure(4)
plot.plot(y_data.iloc[val_index].reset_index(drop=True))
plot.plot(pred_val)
plot.title("val RMSE=%s"%rmse.iloc[0,0])

plot1 = plot.figure(5)
plot.scatter(y_data.iloc[test_index].reset_index(drop=True),pred_test)
plot.title("test R2=%s"%r2.iloc[0,1])
plot1 = plot.figure(6)
plot.plot(y_data.iloc[test_index].reset_index(drop=True))
plot.plot(pred_test)
plot.title("test RMSE=%s"%rmse.iloc[0,1])
plot.show()