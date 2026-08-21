import numpy as np

def softmax(x): 
    if x.ndim == 2: # minibatch情形下，x的维度为(样本序号, 输出结果)

        # keepdims=True 维持了max和sum输出的二维属性，尽管第一维大小为1
        x = x - np.max(x, axis=1, keepdims=True)
        y = np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)
        return y
    
    x = x - np.max(x) # 溢出对策
    return np.exp(x) / np.sum(np.exp(x))

def cross_entropy_err(y, t):
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)
            
    # 监督数据是one-hot-vector的情况下，转换为正确解标签的索引
    if t.size == y.size:
        t = t.argmax(axis=1)
                 
    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size

def im2col(input_data, filter_h, filter_w, stride=1, pad=0):
    """

    Parameters
    ----------
    input_data : 由(数据量, 通道, 高, 长)的4维数组构成的输入数据
    filter_h : 滤波器的高
    filter_w : 滤波器的长
    stride : 步幅
    pad : 填充

    Returns
    -------
    col : 2维数组
    """
    N, C, H, W = input_data.shape
    out_h = (H + 2*pad - filter_h)//stride + 1
    out_w = (W + 2*pad - filter_w)//stride + 1

    # (0,0), (0,0) - 批次和通道维度上各在前后填充0个元素
    # (pad, pad), (pad, pad) - 高和宽维度上各在前后填充pad个元素
    # 'constant' - 填充的元素值为默认值（0）
    img = np.pad(input_data, [(0,0), (0,0), (pad, pad), (pad, pad)], 'constant')

    # 创建一个高维数组用来高可视化地生成col
    # 6维数组col中的每一个元素有6个坐标，它们分别表示：
    # N - 元素所属的图像批次
    # C - 元素所属的通道
    # filter_h - 当卷积核将当前元素覆盖时，元素在卷积核中的竖向坐标
    # filter_w - 当卷积核将当前元素覆盖时，元素在卷积核中的横向坐标
    # out_h - 覆盖当前元素的卷积核的位置对应输出结果位置的竖向坐标
    # out_w - 覆盖当前元素的卷积核的位置对应输出结果位置的横向坐标
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))

    # 以卷积核中的坐标x、y为锚点，填充col
    # y_max为卷积核中同一位置的元素在原图中所能覆盖到的最底部的元素的竖向坐标
    # x_max为卷积核中同一位置的元素在原图中所能覆盖到的最右侧的元素的横向坐标
    for y in range(filter_h):
        y_max = y + stride*out_h 
        for x in range(filter_w):
            x_max = x + stride*out_w
            # 将卷积核中x,y处的元素在卷积计算过程中会接触到的所有原图上的元素填充进col
            col[:, :, y, x, :, :] = img[:, :, y:y_max:stride, x:x_max:stride]

    # transpose操作改变了col的各个轴的位置：
    # (N, out_h, out_w, C, filter_h, filter_w)
    # 最后得到大小为 (N*out_h*out_w, C*filter_h*filter_w)的矩阵
    # 这个矩阵与展开后滤波器的大小(FN, C*FH*FW)是匹配的
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, -1)
    return col

def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
    """

    Parameters
    ----------
    col : 2维数组
    input_shape : 输入数据的形状（例：(10, 1, 28, 28)）
    filter_h : 滤波器的高
    filter_w : 滤波器的长
    stride : 步幅
    pad : 填充

    Returns
    -------
    img : 图像数据
    """
    N, C, H, W = input_shape
    out_h = (H + 2*pad - filter_h)//stride + 1
    out_w = (W + 2*pad - filter_w)//stride + 1

    # 将反向传播过来的col的形状恢复至与正向传播时im2col函数中刚填充完的col的形状一致
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)
    # + stride - 1的作用：
    # y_max的最大可能大小通过计算式 y_max = y + stride*out_h = y + stride*((H + 2*pad - filter_h)//stride + 1)
    # 能够计算得到为 H + 2*pad + stride - 1
    # 虽然numpy能够在数组访问越界时自动截断
    # 但是加上 stride - 1 更加安全
    img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1))
    for y in range(filter_h):
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

    return img[:, :, pad:H + pad, pad:W + pad]