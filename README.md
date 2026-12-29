视频目标检测截图工具onnx模型版

CUDA加速版源码：https://github.com/geckotao/video-analysis/ 

注：此版本程序为非NVIDIA显卡设计，兼容 DirectX 12 的GPU（包括集成显卡，操作系统Windows10 1709+）就可使用GPU加速，有NVIDIA显卡请用CUDA加速版程序更优。


功能简介

本工具可对一个或多个视频文件进行目标检测（基于yolo26x.onnx 模型）自动截图指定类别的目标，并支持以下功能：

选择多个目标类别（如“人”、“自行车”、“小车”等YOLO的80种目标）

设置关注区域（ROI）：只关注指定区域内目标，关注区域外目标检出也不截图

移动目标检测：仅对首次出现或发生移动的目标截图

实时预览处理画面（带检测框和 ROI 显示）

自动跳帧处理（提升速度）

支持在截图上标注目标类别与置信度

支持中文路径与文件名

环境：python 3.11+
依赖：onnxruntime-directml opencv-python pyside6  numpy av

<pre>
模型获取
到Ultralytics下载yolo的pt格式模型
后处理算法已升级为【自适应版本】，可同时兼容两种 ONNX 输出格式：
  1. [batch, 84, 8400]  (标准 YOLOv8/v11 格式，需外部 NMS)
  2. [batch, N, 6]      (自带 NMS 的格式：x1, y1, x2, y2, score, class_id)
因此，无论导出时是否带 NMS 参数，程序都能正确解析。
推荐以下导出方式：
# 安装依赖
pip install ultralytics onnx onnxsim
方式 A：标准导出（推荐，兼容性最好）
# 转换参考源码 :
from ultralytics import YOLO
model = YOLO('yolo26x.pt')
model.export(
    format='onnx',
    imgsz=640,
    dynamic=True,       # 必须开启，以支持 batch_size 批量推理
    simplify=True,      # 优化算子，极大提高 DirectML (GPU) 的兼容性和速度
    opset=12            # 推荐 12 或 17，对 DirectML 最友好
)
方式 B：带 NMS 导出
# 转换参考源码 :
from ultralytics import YOLO
model = YOLO('yolo26x.pt')
model.export(
    format='onnx',
    imgsz=640,
    dynamic=True,
    simplify=True,
    opset=12,
    nms=True            # 强制嵌入 NMS，输出 [batch, N, 6]
)

模型输入形状：['batch', 3, 'height', 'width']
模型输出形状：['batch', 84, 8400] 或 ['batch', N, 6]
</pre>  
