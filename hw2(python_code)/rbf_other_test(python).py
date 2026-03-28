# -*- coding: utf-8 -*-

"""
@author: user
"""
#%%
# rbf layer from https://github.com/PetraVidnerova/rbf_keras
'''
建立 rbfnn 模式(這部分不需更改)
'''

from tensorflow.keras import backend as K
# from keras.engine.topology import Layer
from keras.layers import Layer
from keras.initializers import RandomUniform, Initializer, Constant
import numpy as np


class InitCentersRandom(Initializer):
    """ Initializer for initialization of centers of RBF network
        as random samples from the given data set.
    # Arguments
        X: matrix, dataset to choose the centers from (random rows
          are taken as centers)
    """

    def __init__(self, X):
        self.X = X

    def __call__(self, shape, dtype=None):
        assert shape[1] == self.X.shape[1]
        idx = np.random.randint(self.X.shape[0], size=shape[0])
        return self.X[idx, :]


class RBFLayer(Layer):
    """ Layer of Gaussian RBF units.
    # Example
    ```python
        model = Sequential()
        model.add(RBFLayer(10,
                           initializer=InitCentersRandom(X),
                           betas=1.0,
                           input_shape=(1,)))
        model.add(Dense(1))
    ```
    # Arguments
        output_dim: number of hidden units (i.e. number of outputs of the
                    layer)
        initializer: instance of initiliazer to initialize centers
        betas: float, initial value for betas
    """

    def __init__(self, output_dim, initializer=None, betas=1.0, **kwargs):
        self.output_dim = output_dim
        self.init_betas = betas
        if not initializer:
            self.initializer = RandomUniform(0.0, 1.0)
        else:
            self.initializer = initializer
        super(RBFLayer, self).__init__(**kwargs)

    def build(self, input_shape):

        self.centers = self.add_weight(name='centers',
                                       shape=(self.output_dim, input_shape[1]),
                                       initializer=self.initializer,
                                       trainable=True)
        self.betas = self.add_weight(name='betas',
                                     shape=(self.output_dim,),
                                     initializer=Constant(
                                         value=self.init_betas),
                                     # initializer='ones',
                                     trainable=True)

        super(RBFLayer, self).build(input_shape)

    def call(self, x):

        C = K.expand_dims(self.centers)
        H = K.transpose(C-K.transpose(x))
        return K.exp(-self.betas * K.sum(H**2, axis=1))

        # C = self.centers[np.newaxis, :, :]
        # X = x[:, np.newaxis, :]

        # diffnorm = K.sum((C-X)**2, axis=-1)
        # ret = K.exp( - self.betas * diffnorm)
        # return ret

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.output_dim)

    def get_config(self):
        # have to define get_config to be able to use model_from_json
        config = {
            'output_dim': self.output_dim
        }
        base_config = super(RBFLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))
#%%
import pandas as pd #與Panel、DataFrame 與 Series 相呼應
import numpy as np



#read input & output data
x_train=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\train_X.txt")
x_train=pd.read_csv(x_train, sep="\t",header=0)
y_train=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\train_Y.txt")
y_train=(pd.read_csv(y_train, sep="\t",header=0)).iloc[:,1]

x_test=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\test_X.txt")
x_test=pd.read_csv(x_test, sep="\t",header=0)
y_test=open(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\test_Y_PM25_real.txt")
y_test=(pd.read_csv(y_test, sep="\t",header=0)).iloc[:,1]


#%%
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

other_test_in=x_test.loc[:,usingLabel] #額外測試
other_test_real_out=y_test

#%%
#data normalization

data_in_max=x_train.loc[:,usingLabel].max()
data_in_min=x_train.loc[:,usingLabel].min()
data_real_out_max=y_train.max()
data_real_out_min=y_train.min()

other_test_in_norm=(other_test_in-data_in_min)/(data_in_max-data_in_min)
other_test_in_norm=np.asarray(other_test_in_norm)
other_test_real_out_norm=(other_test_real_out-data_real_out_min)/(data_real_out_max-data_real_out_min)
other_test_real_out_norm=np.asarray(other_test_real_out_norm)

#%%
#model forecasting result
from keras.models import Sequential,load_model
model=load_model(r"C:\Users\ASUS\Documents\Python\ANN_Hw1\hw2(python_code)\pm25\RBF_model_Cross-Validation1-3.keras", custom_objects={'RBFLayer': RBFLayer}) #把儲存好的最佳模式讀入
batch_size=8
pred_other_test=(model.predict(other_test_in_norm,batch_size=batch_size))*(data_real_out_max-data_real_out_min)+data_real_out_min #針對額外測試資料做預測及反正規化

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
rmse.append(np_RMSE(np.asarray(other_test_real_out),pred_other_test))
r2.append(np_R2(np.asarray(other_test_real_out),pred_other_test))

rmse=pd.DataFrame(rmse,columns=['other_test'])
r2=pd.DataFrame(r2,columns=['other_test'])
r2_rmse['r2']=r2
r2_rmse['rmse']=rmse

#%%
import matplotlib.pyplot as plot
plot1 = plot.figure(1)
plot.scatter(other_test_real_out,pred_other_test)
plot.title("other_test R2=%s"%r2.iloc[0,0])
plot1 = plot.figure(2)
plot.plot(other_test_real_out)
plot.plot(pred_other_test)
plot.title("other_test RMSE=%s"%rmse.iloc[0,0])
plot.show()