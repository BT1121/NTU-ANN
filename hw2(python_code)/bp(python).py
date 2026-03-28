# -*- coding: utf-8 -*-
"""
Created on Sun Sep 29 12:58:10 2019

@author: steve
"""

import pandas as pd #與Panel、DataFrame 與 Series 相呼應
import numpy as np

#read input & output data 請更改資料夾路徑
x_train=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\train_X.txt")
x_train=pd.read_csv(x_train, sep="\t",header=0)
y_train=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\train_Y.txt")
y_train=(pd.read_csv(y_train, sep="\t",header=0)).iloc[:,1]

#%%S
#using input label
'''
選擇輸入因子，從list中選擇你認為適合的input factor，並說明原因
'''
usingLabel=[
     't1-PM2.5','t1-NO2',
     't2-PM2.5','t2-NO2',
     't3-PM2.5','t3-NO2',
     't4-PM2.5','t4-NO2',
     't5-PM2.5','t5-NO2',
     't6-PM2.5','t6-NO2',
     't7-PM2.5','t7-NO2',
     't8-PM2.5','t8-NO2',
     't9-PM2.5','t9-NO2'
      ];


'''
三組交叉驗證
'''
# #分成三組
a_index = [i for i in range(0,int(np.round(x_train.shape[0]/3)))]
b_index = [i for i in range(int(np.round(x_train.shape[0]/3)),int(np.round(x_train.shape[0]/3*2)))]
c_index = [i for i in range(int(np.round(x_train.shape[0]/3*2)),x_train.shape[0])]


# #第一次交叉驗證(訓練: a+b , 測試:c)
# name = "Cross-Validation1-"
# x_train_1 = pd.concat([x_train.iloc[a_index],x_train.iloc[b_index]],axis = 0).reset_index()
# y_train_1 = pd.concat([y_train.iloc[a_index],y_train.iloc[b_index]],axis = 0).reset_index().drop('index',axis = 1).squeeze()
# x_test_1 = x_train.iloc[c_index].reset_index()
# y_test_1 = y_train.iloc[c_index].reset_index().drop('index',axis = 1).squeeze()

# data_in=x_train_1.loc[:,usingLabel] #訓練
# data_real_out=y_train_1
# test_in=x_test_1.loc[:,usingLabel] #測試
# test_real_out=y_test_1

# 第二次交叉驗證(訓練: a+c , 測試:b)
name = "Cross-Validation2-"
x_train_2 = pd.concat([x_train.iloc[a_index],x_train.iloc[c_index]],axis = 0).reset_index()
y_train_2 = pd.concat([y_train.iloc[a_index],y_train.iloc[c_index]],axis = 0).reset_index().drop('index',axis = 1).squeeze()
x_test_2 = x_train.iloc[b_index].reset_index()
y_test_2 = y_train.iloc[b_index].reset_index().drop('index',axis = 1).squeeze()

data_in=x_train_2.loc[:,usingLabel] #訓練
data_real_out=y_train_2
test_in=x_test_2.loc[:,usingLabel] #測試
test_real_out=y_test_2

# # # 第三次交叉驗證(訓練: b+c , 測試:a)
# name = "Cross-Validation3-"
# x_train_3 = pd.concat([x_train.iloc[b_index],x_train.iloc[c_index]],axis = 0).reset_index()
# y_train_3 = pd.concat([y_train.iloc[b_index],y_train.iloc[c_index]],axis = 0).reset_index().drop('index',axis = 1).squeeze()
# x_test_3 = x_train.iloc[a_index].reset_index()
# y_test_3 = y_train.iloc[a_index].reset_index().drop('index',axis = 1).squeeze()

# data_in=x_train_3.loc[:,usingLabel] #訓練
# data_real_out=y_train_3
# test_in=x_test_3.loc[:,usingLabel] #測試
# test_real_out=y_test_3


#%%
#data normalization

data_in_max=x_train.loc[:,usingLabel].max()
data_in_min=x_train.loc[:,usingLabel].min()
data_in_norm=(data_in-data_in_min)/(data_in_max-data_in_min)
data_in_norm=np.asarray(data_in_norm)

data_real_out_max=y_train.max()
data_real_out_min=y_train.min()
data_real_out_norm=(data_real_out-data_real_out_min)/(data_real_out_max-data_real_out_min)
data_real_out_norm=np.asarray(data_real_out_norm)

test_in_norm=(test_in-data_in_min)/(data_in_max-data_in_min)
test_in_norm=np.asarray(test_in_norm)
test_real_out_norm=(test_real_out-data_real_out_min)/(data_real_out_max-data_real_out_min)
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
model.add(Dense(10,kernel_initializer='normal'))
model.add(Activation('relu'))
model.add(Dense(10,kernel_initializer='normal'))
model.add(Activation('relu'))

model.add(Dense(1))
learning_rate=1e-4 #設定學習速率
adam = Adam(learning_rate=learning_rate) #設定的優化器
# adam = adam_v2.Adam(lr=learning_rate) #設定的優化器
model.compile(optimizer=adam,loss="mse") #執行設定好的優化器和誤差函數
earlystopper = EarlyStopping(monitor='val_loss', patience=10, verbose=0) #設定early stopping的參數 
checkpoint =ModelCheckpoint(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\BP_modle_"+name+"3"+".keras",save_best_only=True) #設定儲存路徑
#save_best_only=True: 每次迭代儲存模式，我設定了最終只儲存最佳的模式(當驗證誤差最小的時候)
callback_list=[earlystopper,checkpoint]  
model.fit(data_in_norm,data_real_out_norm,epochs=100, batch_size=8,validation_split=0.2,callbacks=callback_list) 
# 執行模式訓練并且把設定好的early stopping以及儲存模式參數套用到訓練中
# more details reference: https://keras.io/

#%%
#model forecasting result
model=load_model(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\BP_modle_"+name+"3"+".keras") #把儲存好的最佳模式讀入
batch_size=8
pred_train=model.predict(data_in_norm)*(data_real_out_max-data_real_out_min)+data_real_out_min #針對訓練資料做預測及反正規化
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
rmse.append(np_RMSE(np.asarray(data_real_out),pred_train))
rmse.append(np_RMSE(np.asarray(test_real_out),pred_test))
r2.append(np_R2(np.asarray(data_real_out),pred_train))
r2.append(np_R2(np.asarray(test_real_out),pred_test))

rmse=np.asarray(rmse).reshape(1,2)
rmse=pd.DataFrame(rmse,columns=['train','test'])
r2=np.asarray(r2).reshape(1,2)
r2=pd.DataFrame(r2,columns=['train','test'])

r2_rmse['r2']=r2
r2_rmse['rmse']=rmse

#%%
import matplotlib.pyplot as plot

plot1 = plot.figure(1)
plot.scatter(data_real_out,pred_train)
plot.title("train R2=%s"%r2.iloc[0,0])
plot1 = plot.figure(2)
plot.plot(data_real_out)
plot.plot(pred_train)
plot.title("train RMSE=%s"%rmse.iloc[0,0])
plot1 = plot.figure(3)
plot.scatter(test_real_out,pred_test)
plot.title("test R2=%s"%r2.iloc[0,1])
plot1 = plot.figure(4)
plot.plot(test_real_out)
plot.plot(pred_test)
plot.title("test RMSE=%s"%rmse.iloc[0,1])

print("=== 模型預測結果 ===")
print("訓練集 RMSE:", rmse.iloc[0,0])
print("測試集 RMSE:", rmse.iloc[0,1])
print("訓練集 R²:", r2.iloc[0,0])
print("測試集 R²:", r2.iloc[0,1])