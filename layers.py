import numpy as np
from functions import softmax, cross_entropy_err, im2col, col2im

class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.dW = None
        self.db = None
        self.original_x_shape = None

    def forward(self, x):
        self.original_x_shape = x.shape
        x = x.reshape(x.shape[0], -1) # 将x展平以适配权重矩阵
        self.x = x
        out = np.dot(x, self.W) + self.b

        return out
    
    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)

        # 还原输入数据的形状（对应张量）
        # *是python的解包运算符，解包original_x_shape得到一个元组
        dx = dx.reshape(*self.original_x_shape)
        return dx

class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        return np.maximum(x ,0)
    
    def backward(self, dout):
        # 这里与书上有些许不同
        dx = dout.copy()
        dx[self.mask] = 0

        return dx

class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None # 损失函数输出
        self.y = None # softmax的输出
        self.t = None # 监督数据

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_err(self.y, self.t)
        
        return self.loss

    def backward(self, dout):
        batch_size = self.t.shape[0]
        if self.t.size == self.y.size: # 监督数据是one-hot-vector的情况
            dx = (self.y - self.t) / batch_size
        else:
            dx = self.y.copy()
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size
        
        return dx*dout

class Convolution:
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad

        # 中间数据（backward的时候用）
        self.x = None
        self.col = None
        self.col_W = None

        # 权重和偏置参数的梯度
        self.dW = None
        self.db = None

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        out_h = 1 + (H + 2 * self.pad - FH) // self.stride
        out_w = 1 + (W + 2 * self.pad - FW) // self.stride

        col = im2col(x, FH, FW, self.stride, self.pad)
        col_W = self.W.reshape(FN, -1).T # 滤波器的展开

        out = np.dot(col, col_W) + self.b
        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

        self.x = x
        self.col = col
        self.col_W = col_W

        return out

    def backward(self, dout):
        FN, C, FH, FW = self.W.shape
        dout = dout.transpose(0, 2, 3, 1).reshape(-1, FN)

        # 向前传播时对于每一个卷积核偏置是一个数值
        # 故反向传播时db应该由每个卷积核对应的dout中的梯度之和组成
        self.db = np.sum(dout, axis=0)
        # dW的计算方法与Afiine层中一致
        self.dW = np.dot(self.col.T, dout)
        #将dW还原成卷积核本来的形状以便优化器进行参数更新
        self.dW = self.dW.transpose(1, 0).reshape(FN, C, FH, FW)

        dcol = np.dot(dout, self.col_W.T)
        dx = col2im(dcol, self.x.shape, FH, FW, self.stride, self.pad)

        return dx

class Pooling:
    def __init__(self, pool_h, pool_w, stride=1, pad=0):
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.stride = stride
        self.pad = pad

        self.x = None
        self.arg_max = None

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = 1 + (H + 2 * self.pad - self.pool_h)//self.stride
        out_w = 1 + (W + 2 * self.pad - self.pool_w)//self.stride

        # 展开
        col = im2col(x, self.pool_h, self.pool_w, self.stride, self.pad)
        col = col.reshape(-1, self.pool_h*self.pool_w)

        # 最大值
        # arg_max记住摊平后的x（col）中每一行最大值的位置
        # 以便在反向传播时在对应位置上传入梯度（与Relu反向传播同理）
        self.arg_max = np.argmax(col, axis=1)
        out = np.max(col, axis=1)
        # 转换
        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)

        self.x = x

        return out

    def backward(self, dout):
        dout = dout.transpose(0, 2, 3, 1) # dout::(N, out_h, out_w, FN)
                
        pool_size = self.pool_h * self.pool_w
        
        # 梯度传播
        dmax = np.zeros((dout.size, pool_size)) # dmax:(N*out_h*out_w*FN, pool_size)
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        
        #变换dmax形状以适配col2im 
        dmax = dmax.reshape(dout.shape + (pool_size,)) # dmax:(N, out_h, out_w, FN, pool_size)
        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1) # dcol:(N*out_h*out_w, FN*pool_size)
                
        dx = col2im(dcol, self.x.shape, self.pool_h, self.pool_w, self.stride, self.pad)
                
        return dx