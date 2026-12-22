视频目标检测截图工具onnx模型版

CUDA加速版源码：https://github.com/geckotao/video-analysis/ 

注：此版本程序为非NVIDIA显卡设计，兼容 DirectX 12 的GPU（包括集成显卡，操作系统Windows10 1709+）就可使用GPU加速，有NVIDIA显卡请用CUDA加速版程序更优。


功能简介

本工具可对一个或多个视频文件进行目标检测（基于yolo26x.onnx 模型）自动截图指定类别的目标，并支持以下功能：

选择多个目标类别（如“人”、“自行车”、“小车”等YOLO的80种目标）

设置关注区域（ROI）：只在指定区域内检测目标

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
标准 Ultralytics 导出默认不带 NMS，转换模型必须带上nms=True  参数
模型输入形状：['batch', 3, 'height', 'width'] | 输出形状：['batch',  'num_detections', 6]
# 安装 ultralytics
pip install ultralytics onnx onnxsim
转换参考源码:
# convert_yolo26_to_onnx.py
from ultralytics import YOLO
# 1. 加载您的模型
model = YOLO('yolo26x.pt')
# 2. 导出为 ONNX (关键参数已标注)
model.export(
    format='onnx',
    imgsz=640,          
    dynamic=True,       # 必须开启，以支持  batch_size批量推理
    simplify=True,      # 优化算子，极大提高 DirectML (GPU) 的兼容性和速度
    opset=12,           # 推荐 12 或 17，对 DirectML 最友好
    nms=True            # 【核心关键】：强制在 ONNX 图中嵌入 NMS，输出变为 [1, num_detections, 6]
)
print("导出成功！生成了 yolo26x.onnx")

</pre>  
