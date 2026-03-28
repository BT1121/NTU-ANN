# -*- coding: utf-8 -*-
"""
Created on Wed Oct  4 13:09:53 2023

@author: USER
"""
import pandas as pd #與Panel、DataFrame 與 Series 相呼應
import numpy as np


#read input & output data
x_data=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\X_data.txt")
x_data=pd.read_csv(x_data, sep="\t",header=0)
y_data=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\Y_data.txt")
y_data=(pd.read_csv(y_data, sep="\t",header=0)).iloc[:,1]

x_test=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\test_X.txt")
x_test=pd.read_csv(x_test, sep="\t",header=0)
y_test=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\test_Y_MG_real.txt")
y_test=(pd.read_csv(y_test, sep="\t",header=0)).iloc[:,1]

#%%
#data normalization

data_in_max=x_data.iloc[:,1:].max()
data_in_min=x_data.iloc[:,1:].min()
data_real_out_max=y_data.max()
data_real_out_min=y_data.min()

other_test_in_norm=(x_test.iloc[:,1:]-data_in_min)/(data_in_max-data_in_min)
other_test_in_norm=np.asarray(other_test_in_norm)
other_test_real_out_norm=(y_test-data_real_out_min)/(data_real_out_max-data_real_out_min)
other_test_real_out_norm=np.asarray(other_test_real_out_norm)

#%%
#model forecasting result
from keras.models import Sequential,load_model
model=load_model(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code_mackey-class)\mackey-glass\MackeyGlass\BP_model_1.keras") #**記得要換成最好模式儲存的路徑哦~(把儲存好的最佳模式讀入)
batch_size=8
pred_other_test=model.predict(other_test_in_norm)*(data_real_out_max-data_real_out_min)+data_real_out_min #針對額外測試資料做預測及反正規化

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
rmse.append(np_RMSE(np.asarray(y_test),pred_other_test))
r2.append(np_R2(np.asarray(y_test),pred_other_test))

rmse=pd.DataFrame(rmse,columns=['other_test'])
r2=pd.DataFrame(r2,columns=['other_test'])
r2_rmse['r2']=r2
r2_rmse['rmse']=rmse

#%%
import matplotlib.pyplot as plot
plot1 = plot.figure(1)
plot.scatter(y_test,pred_other_test)
plot.title("other_test R2=%s"%r2.iloc[0,0])
plot1 = plot.figure(2)
plot.plot(y_test)
plot.plot(pred_other_test)
plot.title("other_test RMSE=%s"%rmse.iloc[0,0])
plot.show()