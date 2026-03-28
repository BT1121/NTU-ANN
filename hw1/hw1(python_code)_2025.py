# -*- coding: utf-8 -*-
"""
呼叫套件
"""

import numpy as np
import math
import random
import matplotlib.pyplot as plot
from mpl_toolkits.mplot3d import Axes3D #繪製3D座標的函式

#%%
"""
建構函數
"""
# function sinx+3y^2
def f2(p):
    n=len(p)
    f=[[]*1 for i in range(0,len(p))]
    for j in range(0,n):
        f[j]=math.sin(p[j,0])+ 3* math.pow(p[j,1],2)
    f=np.asarray(f)
    return f

# plot result function
def plot_Result(real_in,real_out,simulate_out,state_string):
    rmse=np.sqrt((np.square(real_out - simulate_out)).mean());
    r=round(np.corrcoef((real_out,simulate_out))[0,1],3)
    plot.figure(0)
    plot.plot(real_out,'b',linewidth=2)
    plot.plot(simulate_out,'r',linewidth=1)
    plot.title('%s RMSE=%s'%(state_string,rmse))
    plot.legend(['target output','model output'],loc ="upper right")
    plot.show()
    plot.clf()
    plot.figure(1)
    plot.scatter(real_out,simulate_out)
    plot.title('%s Regression R=%s'%(state_string,r))
    plot.show()
    plot.clf()
    fig3=plot.figure(2)
    # ax=Axes3D(fig3)
    # ax.scatter(real_in[:,0],real_in[:,1],np.expand_dims(real_out,axis=1),'bo')
    # ax.scatter(real_in[:,0],real_in[:,1],np.expand_dims(simulate_out,axis=1),'rx')
    fig, ax = plot.subplots(subplot_kw={"projection": "3d"})
    ax.scatter(real_in[:,0], real_in[:,1], np.expand_dims(real_out,axis=1),c = 'cyan')
    ax.scatter(real_in[:,0], real_in[:,1], np.expand_dims(simulate_out,axis=1),c ='fuchsia')

    plot.title('%s RMSE=%s'%(state_string,rmse))
    ax.set_xlabel("x");ax.set_ylabel("y");ax.set_zlabel("f(x,y)")
    plot.show()
    plot.clf()
    return rmse, r

#%%
# 1
data_in = np.asarray([[random.random()*9+1 for j in range(0,2)] for i in range(500)]) 
data_real_out = f2(data_in)

#%%
# 訓練，驗證，測試資料索引值設定
train_index =  [i for i in range(0,300)]
val_index   =  [i for i in range(300,401)]
test_index  =  [i for i in range(401,500)]

#%%
# 2
data_in_max =  (data_in[train_index,:]).max(axis=0)
data_in_min =  (data_in[train_index,:]).min(axis=0)
data_in_Norm = (data_in - data_in_min) / (data_in_max - data_in_min);
data_real_out_max =  (data_real_out[train_index]).max(axis=0)
data_real_out_min =  (data_real_out[train_index]).min(axis=0)
data_real_out_Norm = (data_real_out - data_real_out_min) / (data_real_out_max - data_real_out_min)

#%%

"""
建構BPNN 模式
"""

from keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from keras.optimizers import Adam


epochs=50

model = Sequential() 
model.add(Dense(36,input_shape = (2,),kernel_initializer='glorot_uniform'))
print (model.weights)
model.add(Activation('relu'))
model.add(Dense(1))

learning_rate=0.01
adam = Adam(learning_rate=learning_rate)

model.compile(loss= 'mse',
              optimizer=adam)

history = model.fit(data_in_Norm[train_index,:], data_real_out_Norm[train_index],
                    epochs=epochs,
                    verbose=1,
                    shuffle=False,
                    validation_data=(data_in_Norm[val_index,:], data_real_out_Norm[val_index]))
print (model.weights)
# 網路模擬輸出值
data_out_Norm = model.predict(data_in_Norm);
# 3
data_out = np.squeeze(data_out_Norm * (data_real_out_max - data_real_out_min) + data_real_out_min)
#%%
#訓練資料繪圖
[train_rmse, train_R]=plot_Result(data_in[train_index],data_real_out[train_index],data_out[train_index],'Training')
#驗證資料繪圖
[val_rmse, val_R] =plot_Result(data_in[val_index],data_real_out[val_index],data_out[val_index],'Validation')    
#測試資料繪圖
[test_rmse, test_R] =plot_Result(data_in[test_index],data_real_out[test_index],data_out[test_index],'Testing')    


