import numpy as np
from collections import OrderedDict
import pickle
import layers

class SimpleConvNet:
    """
        Architecture
        ----------
        conv - relu - pool - affine - relu - affine - softmax
        
        Parameters
        ----------
        input_shape : 输入形状（MNIST的情况下为(1, 28, 28)）
        conv_param  : 卷积层参数字典（卷积核数量，卷积核大小，填充，卷积核移动步长）
        hidden_size : 隐藏层（第一个Affine层）的神经元数量
        output_size : 神经网络输出大小（MNIST的情况下为10）
        weight_init_std : 权重初始值标准差
        
    """
    def __init__(self, input_shape=(1, 28, 28),
                 conv_param = {'filter_num':30, 'filter_size':5, 'pad':0, 'stride':1},
                 hidden_size=100, output_size=10, weight_init_std=0.01):
        filter_num = conv_param['filter_num']
        filter_size = conv_param['filter_size']
        filter_stride = conv_param['stride']
        pad = conv_param['pad']
        input_size = input_shape[1] # 网络假设输入的图片是正方形图片
        conv_output_size = (input_size - filter_size + 2*pad) // filter_stride + 1
        # pool_output_size是池化层后全连接层输入神经元总数
        # 当前CNN池化层的池化窗口为2*2大小，步幅按一般做法设为与池化窗口边长相同
        # 故池化层输出特征图边长为卷积层输出特征图的边长的一半
        pool_output_size = int(filter_num*(conv_output_size/2)*(conv_output_size/2))

        # 初始化权重
        self.params = {}
        self.params['W1'] = weight_init_std * \
                            np.random.randn(filter_num, input_shape[0], filter_size, filter_size)
        self.params['b1'] = np.zeros(filter_num)
        self.params['W2'] = weight_init_std * \
                            np.random.randn(pool_output_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)
        self.params['W3'] = weight_init_std * \
                            np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)

        # 组装网络
        self.layers = OrderedDict()
        self.layers['Conv1'] = layers.Convolution(self.params['W1'],
                                                  self.params['b1'],
                                                  conv_param['stride'],
                                                  conv_param['pad'])
        self.layers['ReLU1'] = layers.ReLU()
        self.layers['Pool1'] = layers.Pooling(pool_h=2, pool_w=2, stride=2)
        self.layers['Affine1'] = layers.Affine(self.params['W2'], self.params['b2'])
        self.layers['ReLU2'] = layers.ReLU()
        self.layers['Affine2'] = layers.Affine(self.params['W3'], self.params['b3'])
        self.last_layer = layers.SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x, t, batch_size=100, sample_size=1000):
        # 若指定的用于计算精度的测试样本数量小于测试集的大小
        if sample_size < x.shape[0]: 
            idx = np.random.choice(x.shape[0], sample_size, replace=False)
            x, t = x[idx], t[idx]
        if t.ndim != 1:
            t = np.argmax(t, axis=1) # 适配t为one_hot_vector的情况
        acc = 0.0
        for i in range(0, x.shape[0], batch_size):
            y = np.argmax(self.predict(x[i:i+batch_size]), axis=1)
            acc += np.sum(y == t[i:i+batch_size])
        return acc / x.shape[0]

    def gradient(self, x, t):
        # 前向传播
        loss = self.loss(x, t)

        # 反向传播
        dout = 1
        dout = self.last_layer.backward(dout)

        layers_rev = list(self.layers.values())
        layers_rev.reverse()
        for layer in layers_rev:
            dout = layer.backward(dout)

        # 计算梯度
        grads = {}
        grads['W1'] = self.layers['Conv1'].dW
        grads['b1'] = self.layers['Conv1'].db
        grads['W2'] = self.layers['Affine1'].dW
        grads['b2'] = self.layers['Affine1'].db
        grads['W3'] = self.layers['Affine2'].dW
        grads['b3'] = self.layers['Affine2'].db

        return grads, loss

    def load_params(self, file_name):
        with open(file_name, 'rb') as f: # 使用二进制读写速度更快
            params = pickle.load(f)
        for key, val in params.items():
            self.params[key] = val

        # 将参数写入各层中
        self.layers['Conv1'].W = self.params['W1']
        self.layers['Conv1'].b = self.params['b1']
        self.layers['Affine1'].W = self.params['W2']
        self.layers['Affine1'].b = self.params['b2']
        self.layers['Affine2'].W = self.params['W3']
        self.layers['Affine2'].b = self.params['b3']

    def save_params(self, file_name):
        with open(file_name, 'wb') as f:
            pickle.dump(self.params, f)