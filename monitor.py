import matplotlib.pyplot as plt
import numpy as np

class Monitor:
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs

        # 记录训练过程中损失函数、精度和测试过程中精度的变化
        self.train_loss_list = []
        self.train_acc_list = []
        self.test_acc_list = []

        # 作为缓冲区记录当前batch中每一次迭代计算得到的损失函数值
        self._loss_buffer = []

        # 图像，ax_loss和ax_acc是两个Axes对象，各自拥有独立的坐标区域
        self.fig = plt.figure(figsize=(12, 4)) # 建一张12*4英寸的画布
        # 将画布划分为1行2列，将第1行第1列作为损失函数的作图区域
        self.ax_loss = self.fig.add_subplot(1, 2, 1) 
        # 将画布划分为1行2列，将第1行第2列作为精度的作图区域
        self.ax_acc  = self.fig.add_subplot(1, 2, 2) 

        # 创建线对象，之后用set_data原地更新
        # 等号前的逗号表示取plot函数返回列表的第一个值，是社区约定俗成的写法
        self.line_loss, = self.ax_loss.plot([], [], 'b-', label='train loss')
        self.line_train_acc, = self.ax_acc.plot([], [], 'g-', label='train')
        self.line_test_acc, = self.ax_acc.plot([], [], 'r-', label='test')

        # 增加标题，轴标签，网格和图例
        self.ax_loss.set_title('Loss')
        self.ax_loss.set_xlabel('epoch')
        self.ax_loss.set_ylabel('loss')
        self.ax_loss.grid(True)
        self.ax_loss.legend()

        self.ax_acc.set_title('Accuracy')
        self.ax_acc.set_xlabel('epoch')
        self.ax_acc.set_ylabel('accuracy')
        self.ax_acc.grid(True)
        self.ax_acc.legend()

        # 自动调整子图间距，防止在增加轴标签等元素后出现重叠
        self.fig.tight_layout()

        self.fig.show()

        self.fig.canvas.draw_idle() # 请求重绘
        self.fig.canvas.flush_events() # 处理 GUI 事件，执行重绘

    def add_loss(self, loss): # 向缓冲区中存入一个损失函数值
        self._loss_buffer.append(loss)

    def append_loss(self):
        # 将整个缓冲区的所有损失函数值作算术平均并记录，然后清空缓存
        epoch_mean_loss = float(np.mean(self._loss_buffer))
        self.train_loss_list.append(epoch_mean_loss)
        self._loss_buffer = []

    def append_train_acc(self, acc):
        self.train_acc_list.append(acc)

    def append_test_acc(self, acc):
        self.test_acc_list.append(acc)

    def update(self, epochs_completed):
        """epoch 结束时调用：更新曲线，刷新窗口"""
        # 终端文本反馈
        print(f"当前进度：{epochs_completed} epoch(es) / {self.total_epochs} epochs")
        print(f"当前准确率：{self.test_acc_list[-1]:.4f}") #格式化打印：保留四位小数

        # 更新线对象中的数据
        axis_epochs = range(1, epochs_completed + 1)

        self.line_loss.set_data(axis_epochs, self.train_loss_list)
        self.ax_loss.relim()
        self.ax_loss.autoscale_view()

        self.line_train_acc.set_data(axis_epochs, self.train_acc_list)
        self.line_test_acc.set_data(axis_epochs, self.test_acc_list)
        self.ax_acc.relim()
        self.ax_acc.autoscale_view()

        self.fig.canvas.draw_idle() # 请求重绘
        self.fig.canvas.flush_events() # 处理 GUI 事件，执行重绘

    def finish(self, figname="training_curves.png"):
        """训练结束后调用：窗口停在屏幕上，并把图存到磁盘"""

        self.fig.savefig(figname)
        print(f"训练过程中损失函数和精度的变化图像已保存到{figname}")
        plt.show()


    