import os
import numpy as np
import optimizer
from monitor import Monitor
from net import SimpleConvNet
from dataset.mnist import load_mnist

PARAMS_FILE = "params.pkl"

np.random.seed(0) # 设置全局随机数种子确保训练过程能复现

(x_train, t_train), (x_test, t_test) = \
    load_mnist(normalize=True, flatten=False, one_hot_label=True)

total_epochs_num = 50 # 训练的总epoch数
train_size = x_train.shape[0] # 训练数据个数
batch_size = 100
learning_rate = 0.1

network = SimpleConvNet()
optimize = optimizer.SGD(learning_rate)
mon = Monitor(total_epochs_num)

iter_per_epoch = (train_size + batch_size - 1) // batch_size

indices = np.arange(train_size) # 用于打乱的训练数据索引

# 训练开始前检测到已有参数文件则询问是否载入
if os.path.exists(PARAMS_FILE):
    answer = input(f"检测到已有参数文件 {PARAMS_FILE}，是否载入继续训练？(y/n): ")
    if answer.lower().strip() == 'y':
        network.load_params(PARAMS_FILE)
        print(f"已从 {PARAMS_FILE} 加载参数")
    else:
        print("不载入参数，网络参数保持随机初始化状态")
else:
    print(f"未检测到当前目录下有参数文件，网络参数保持随机初始化状态")

print("神经网络训练开始……")

try:
    for epoch in range(total_epochs_num):

        # 每个epoch开始时打乱训练数据
        np.random.shuffle(indices)

        # 遍历batch
        for i in range(iter_per_epoch):
            # 计算当前batch对应于x_train中的开始与结束索引
            start = i * batch_size
            end = min(start + batch_size, train_size)
            batch_indices = indices[start:end]
            x_batch = x_train[batch_indices]
            t_batch = t_train[batch_indices]

            # 梯度计算与更新
            grad, loss = network.gradient(x_batch, t_batch)
            optimize.update(network.params, grad)
            mon.add_loss(loss)

        # 一个epoch结束后计算准确率和平均损失函数值
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        mon.append_train_acc(train_acc)
        mon.append_test_acc(test_acc)
        mon.append_loss()
        # 打印进度与当前准确率
        mon.update(epoch + 1)

except KeyboardInterrupt:
    print("训练已手动中止，正在保存参数……")
finally:
    network.save_params(PARAMS_FILE)
    print(f"参数已保存到{PARAMS_FILE}")
    mon.finish()

