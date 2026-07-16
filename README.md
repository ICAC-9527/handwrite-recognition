🔢 智能手写数字识别系统
基于 MNIST 数据集与 CNN 卷积神经网络的手写数字识别项目，在 Kali Linux 环境下开发。支持批量图片识别和实时手写画布识别两种模式，具备智能图像预处理与纠错学习功能。

✨ 功能特性
功能	说明
📸 批量识别	自动读取文件夹中的图片，批量识别数字
🎨 实时手写	OpenCV 画布实时手写，即时识别
🔧 模型训练	内置训练模块，几分钟完成模型训练
🧠 智能预处理	自动适应黑白背景、去除横线干扰、轮廓裁剪居中
💾 纠错学习	识别错误时可保存纠正样本到 SQLite，用于后续训练
🏗️ 模型架构
轻量级 CNN，兼顾精度与速度：

Conv2D(32, 3×3) → MaxPooling(2×2)
Conv2D(64, 3×3) → MaxPooling(2×2)
Flatten → Dense(128) → Dropout(0.5) → Dense(10, softmax)
训练策略：

数据增强：旋转 ±10°、平移 10%、缩放 10%、剪切 10%
Early Stopping：监控 val_loss，patience=5
ReduceLROnPlateau：动态调整学习率
ModelCheckpoint：保存验证集最优模型
📂 项目结构
handwrite-recognition/
├── mnist.py                  # 主程序
├── mnist_fast_model.h5       # 预训练模型
├── num_recognize/            # 测试图片目录
│   └── *.jpg
├── requirements.txt          # Python 依赖
└── README.md
🚀 快速开始
环境要求
Python 3.8+
OpenCV（需要 GUI 支持，用于手写画布）
TensorFlow / Keras
安装依赖
bash
pip install -r requirements.txt
运行
bash
python mnist.py
启动后选择功能：

============================================================
🔧 智能手写数字识别系统（稳定版）
============================================================
  1 - 批量识别图片（支持白底/黑底自动适应+去横线）
  2 - 手写数字识别（黑背景，白笔画）
  3 - 重新训练模型（几分钟完成）
============================================================
选项	说明
1	批量识别 num_recognize/ 文件夹中的图片
2	打开 OpenCV 手写画布，鼠标书写数字
3	重新训练模型
手写画布操作
按键	功能
R	识别当前画布上的数字
C	清空画布
S	保存纠正样本（输入正确标签）
Q / ESC	退出
🧩 智能图像预处理
项目针对实际场景做了多项预处理优化：

自动黑白背景判断 — 取图像四角像素均值，自动判断是否需要反转
横线去除 — 形态学开运算去除作业本横线等水平干扰线
OTSU 二值化 — 自适应阈值，无需手动调参
轮廓裁剪 — 提取数字主体区域，去除多余空白
比例缩放居中 — 保持长宽比缩放至 20×20，居中填充至 28×28
🛠️ 技术栈
技术	用途
TensorFlow / Keras	深度学习框架
OpenCV	图像处理 + 手写画布 GUI
SQLite	纠错样本存储
NumPy	数据计算
📝 开发环境
OS: Kali Linux
Python: 3.8+
GPU: 仅需 CPU 即可训练和推理
📄 License
MIT License - 仅供学习交流使用
