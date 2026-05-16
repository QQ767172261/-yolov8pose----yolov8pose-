基于yolov8-pose在自建数据集上进行训练 关键点为指针端点，表盘中心，刻度盘起点和终点
@[toc]

**描述：**
**基于yolov8-pose在自建数据集上进行训练
✔识别关键点为指针端点，表盘中心，刻度盘起点和终点
✔根据上述识别到4个关键点结果，基于角度法完成读数任务，进行高精度读表；**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/366bdd654c154c95a2d7483fb3542675.png)
使用 **YOLOv8-Pose** 在自建数据集上进行指针仪表的读数任务，我们需要完成以下几个步骤：环境搭建、数据准备、模型训练、关键点识别、基于角度计算的读数任务。下面将详细介绍这些步骤，代码示例，仅供参考学习
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b8b7aa6b9729417687cbfe37dd56ec84.png)


### 完整代码 `chen_predict.py`

```python
from ultralytics import YOLO
import cv2
import math

# 加载模型
model = YOLO('best.pt')
objs_labels = model.names

# 在图片列表上运行批量推理
results = model(["../datas/test_data/roi_image_0_20240712105258.jpg"], save=False, imgsz=640)

frame = cv2.imread("../datas/test_data/roi_image_0_20240712105258.jpg")
frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# 定义颜色常量
RED = (255, 0, 0)    # 红色
GREEN = (0, 255, 0)  # 绿色
BLUE = (0, 0, 255)   # 蓝色
PURPLE = (255, 0, 255)  # 紫色
YELLOW = (255, 255, 0)  # 黄色

# 存储各类别的关键点
pointer_keypoints = None
start_keypoints = None
end_keypoints = None

# 设置实际量程
actual_range = 0.1  # 修改为您的实际量程（例如：0-100）

def calculate_angle(point1, point2):
    """计算两点间的角度"""
    x1, y1 = point1
    x2, y2 = point2
    angle = math.atan2(y2 - y1, x2 - x1) * (180 / math.pi)
    if angle < 0:
        angle += 360
    return angle

def read_meter(pointer_end, dial_center, scale_start, scale_end, actual_range):
    """基于关键点位置读取表盘数值"""
    
    # 计算指针相对于表盘中心的角度
    angle_pointer = calculate_angle(dial_center[:2], pointer_end[:2])
    angle_scale_start = calculate_angle(dial_center[:2], scale_start[:2])
    angle_scale_end = calculate_angle(dial_center[:2], scale_end[:2])
    
    # 假设刻度范围是0到100
    max_value = actual_range
    min_value = 0
    
    # 计算比例因子
    total_degrees = abs(angle_scale_start - angle_scale_end)
    value_per_degree = (max_value - min_value) / total_degrees
    
    # 计算读数
    if angle_pointer > angle_scale_start:
        reading = ((angle_pointer - angle_scale_start) % 360) * value_per_degree + min_value
    else:
        reading = ((angle_scale_start - angle_pointer) % 360) * value_per_degree + min_value
    
    # 归一化读数到实际值域
    if reading > max_value:
        reading -= max_value
    
    return reading

for result in results:
    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = objs_labels[cls_id]
        
        keypoints = result.keypoints[0].cpu().numpy()
        
        if label == 'pointer_end':
            pointer_keypoints = keypoints
        elif label == 'scale_start':
            start_keypoints = keypoints
        elif label == 'scale_end':
            end_keypoints = keypoints

if pointer_keypoints is not None and start_keypoints is not None and end_keypoints is not None:
    reading = read_meter(
        pointer_keypoints,
        [frame.shape[1] // 2, frame.shape[0] // 2],  # 假设表盘中心在图像中心
        start_keypoints,
        end_keypoints,
        actual_range
    )
    print(f"读数结果: {reading}")
else:
    print("未找到所有关键点")

# 显示图像
cv2.imshow("Frame", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b91eed30bedf4722806a455828cb4632.jpeg)

### 注意事项

1. **关键点标签**：确保数据集标注中，`pointer_end`, `scale_start`, `scale_end` 的标签与模型训练时一致。
2. **表盘中心**：上述代码假设表盘中心位于图像中心，如果实际情况不同，请调整 `dial_center` 参数。
3. **实际量程**：根据你的仪表实际量程调整 `actual_range` 变量。
4. **路径配置**：根据你的项目目录结构调整图片路径。


### 环境搭建

#### 1. 安装 CUDA 驱动（GPU 加速）

确保同学你的 NVIDIA 显卡驱动已安装并支持 CUDA：

```bash
nvidia-smi
```

输出应显示 GPU 型号和 CUDA 版本（推荐 ≥ 11.8）。

#### 2. 安装 Anaconda（Python 包管理器）

前往 [Anaconda官网](https://www.anaconda.com/products/distribution) 下载并安装 Anaconda（支持 Windows/Linux/macOS）。

#### 3. 创建 Python 虚拟环境

```bash
# 创建名为 meter_reading 的环境，使用 Python 3.9
conda create -n meter_reading python=3.9

# 激活环境
conda activate meter_reading
```

#### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 YOLOv8 官方库
pip install ultralytics opencv-python numpy matplotlib tqdm scikit-learn pandas pillow

# 可选：TensorBoard 可视化
pip install tensorboard

# 验证安装
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
# 应输出 True 表示 GPU 可用
```

### 数据准备

假设你的数据集已经标注好，并且包含以下四个关键点：
- 指针端点
- 表盘中心
- 刻度盘起点
- 刻度盘终点

数据目录结构示例如下：

```
meter_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml       # 数据配置文件
```

`data.yaml` 示例：

```yaml
train: ./meter_dataset/images/train
val: ./meter_dataset/images/val

nc: 4  # 关键点数量
names: ['pointer_end', 'dial_center', 'scale_start', 'scale_end']
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5632c83d742445d5a728743384d57c37.png)

### 训练 YOLOv8-Pose 模型

由于 YOLOv8-Pose 主要用于人体姿态估计，这里我们调整其用于仪表的关键点检测。首先加载预训练模型并进行微调。

```python
from ultralytics import YOLO

# 加载官方预训练模型（可能需要根据实际情况选择合适的模型）
model = YOLO('yolov8-pose.pt')  # 或者使用 yolov8m-pose.pt 以获得更好的性能

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=200,                 # 根据数据量调整
    batch=16,                   # 根据显存调整
    imgsz=640,
    optimizer='AdamW',
    lr0=0.001,
    augment=True,
    project='runs/train',
    name='meter_reading_pose'
)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c07093128ddf48339340b3716ce257a2.jpeg)

### 关键点识别与读数任务

在完成训练后，我们可以利用模型预测结果来计算指针的角度，并据此读取表盘上的数值。

#### 推理代码示例

```python
import cv2
import math
import numpy as np

def calculate_angle(point1, point2):
    """计算两点间的角度"""
    x1, y1 = point1
    x2, y2 = point2
    angle = math.atan2(y2 - y1, x2 - x1) * (180 / math.pi)
    if angle < 0:
        angle += 360
    return angle

def read_meter(predictions):
    """基于关键点位置读取表盘数值"""
    pointer_end = None
    dial_center = None
    scale_start = None
    scale_end = None
    
    for pred in predictions:
        if pred['label'] == 'pointer_end':
            pointer_end = pred['keypoints']
        elif pred['label'] == 'dial_center':
            dial_center = pred['keypoints']
        elif pred['label'] == 'scale_start':
            scale_start = pred['keypoints']
        elif pred['label'] == 'scale_end':
            scale_end = pred['keypoints']
    
    if not all([pointer_end, dial_center, scale_start, scale_end]):
        raise ValueError("未找到所有关键点")
    
    # 计算指针相对于表盘中心的角度
    angle_pointer = calculate_angle(dial_center[:2], pointer_end[:2])
    angle_scale_start = calculate_angle(dial_center[:2], scale_start[:2])
    angle_scale_end = calculate_angle(dial_center[:2], scale_end[:2])
    
    # 假设刻度范围是0到100
    max_value = 100
    min_value = 0
    
    # 计算比例因子
    total_degrees = abs(angle_scale_start - angle_scale_end)
    value_per_degree = (max_value - min_value) / total_degrees
    
    # 计算读数
    if angle_pointer > angle_scale_start:
        reading = ((angle_pointer - angle_scale_start) % 360) * value_per_degree + min_value
    else:
        reading = ((angle_scale_start - angle_pointer) % 360) * value_per_degree + min_value
    
    # 归一化读数到实际值域
    if reading > max_value:
        reading -= max_value
    
    return reading

# 加载最佳模型
model = YOLO('runs/train/meter_reading_pose/weights/best.pt')

# 推理
results = model.predict(source='test_image.jpg', conf=0.5)

# 获取预测结果
predictions = results[0].keypoints  # 假设返回的是关键点坐标

# 执行读数任务
reading = read_meter(predictions)
print(f"读数结果: {reading}")
```

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3b59a252d80940398338623fada9c6d8.png)
深度学习模型架构，用于图像处理任务（如目标检测、语义分割等）。该模型包含多个卷积层、池化层和上采样层，使用了空间金字塔池化（SPPF）模块来增强特征表示。使用 PyTorch 框架。

### 1. 导入必要的库

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

### 2. 定义基础组件

#### 卷积块 (CBS)

```python
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))
```

#### 空间金字塔池化 (SPPF)

```python
class SPPF(nn.Module):
    def __init__(self, in_channels, out_channels, pool_sizes=[5, 9, 13]):
        super(SPPF, self).__init__()
        self.pool_layers = nn.ModuleList([nn.MaxPool2d(pool_size, 1, pool_size // 2) for pool_size in pool_sizes])
        self.conv = ConvBlock(in_channels * (len(pool_sizes) + 1), out_channels, 1, 1, 0)

    def forward(self, x):
        features = [x]
        for pool_layer in self.pool_layers:
            features.append(pool_layer(x))
        return self.conv(torch.cat(features, dim=1))
```

### 3. 定义主网络

```python
class CustomModel(nn.Module):
    def __init__(self, num_classes):
        super(CustomModel, self).__init__()

        # 初始卷积层
        self.init_conv = ConvBlock(3, 64, 6, 2, 2)

        # 下采样和特征提取
        self.downsample1 = nn.Sequential(
            ConvBlock(64, 128, 3, 2, 1),
            ConvBlock(128, 128, 3, 1, 1)
        )
        self.downsample2 = nn.Sequential(
            ConvBlock(128, 256, 3, 2, 1),
            ConvBlock(256, 256, 3, 1, 1)
        )
        self.downsample3 = nn.Sequential(
            ConvBlock(256, 512, 3, 2, 1),
            ConvBlock(512, 512, 3, 1, 1)
        )

        # SPPF模块
        self.sppf = SPPF(512, 512)

        # 上采样和融合
        self.upconv1 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.fuse1 = nn.Sequential(
            ConvBlock(512, 256, 1, 1, 0),
            ConvBlock(256, 256, 3, 1, 1)
        )
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.fuse2 = nn.Sequential(
            ConvBlock(256, 128, 1, 1, 0),
            ConvBlock(128, 128, 3, 1, 1)
        )

        # 输出层
        self.out_conv1 = nn.Conv2d(128, num_classes, 1, 1, 0)
        self.out_conv2 = nn.Conv2d(256, num_classes, 1, 1, 0)
        self.out_conv3 = nn.Conv2d(512, num_classes, 1, 1, 0)

    def forward(self, x):
        x = self.init_conv(x)

        d1 = self.downsample1(x)
        d2 = self.downsample2(d1)
        d3 = self.downsample3(d2)

        sppf_out = self.sppf(d3)

        up1 = self.upconv1(sppf_out)
        fuse1 = torch.cat((up1, d2), dim=1)
        fuse1_out = self.fuse1(fuse1)

        up2 = self.upconv2(fuse1_out)
        fuse2 = torch.cat((up2, d1), dim=1)
        fuse2_out = self.fuse2(fuse2)

        out1 = self.out_conv1(fuse2_out)
        out2 = self.out_conv2(fuse1_out)
        out3 = self.out_conv3(sppf_out)

        return out1, out2, out3
```

### 4. 使用模型

```python
# 初始化模型
model = CustomModel(num_classes=10)

# 输入数据
input_data = torch.randn(1, 3, 224, 224)

# 前向传播
outputs = model(input_data)

# 打印输出形状
for output in outputs:
    print(output.shape)
```


