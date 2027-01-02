# -- coding: utf-8 --
update = "2027-01-01"
import sys
import os
import cv2
import time
import threading
import queue
import numpy as np
import configparser
import traceback
import datetime
import unicodedata
import re
import subprocess
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any

# ================= PySide6 UI 库导入 =================
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QLineEdit, QPushButton,
    QCheckBox, QProgressBar, QTextEdit, QFileDialog, QMessageBox,
    QScrollArea, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QDialog,
    QSizePolicy, QSplashScreen, QListWidget, QListWidgetItem
)
from PySide6.QtGui import QPixmap, QImage, QIcon, QPen, QColor, QPainter, QFont
from PySide6.QtCore import Qt, QTimer, QPoint, Signal, QRect

# ================= 依赖检查 =================
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
    ort.set_default_logger_severity(3)
except ImportError:
    ONNX_AVAILABLE = False

try:
    import av
    PYAV_AVAILABLE = True
except ImportError:
    PYAV_AVAILABLE = False

# ================= 获取基础路径的辅助函数 =================
def get_base_dir() -> Path:
    is_compiled = getattr(sys, 'frozen', False) or "__compiled__" in globals() or "__compiled__" in dir()
    if is_compiled:
        return Path(sys.executable).parent
    return Path(__file__).parent

BASE_DIR = get_base_dir()

# ================= 常量与配置 =================
CONFIG_PATH = str(BASE_DIR / 'set.ini')
LOG_DIR = BASE_DIR / "logs"
LOG_FILE_PATH = LOG_DIR / "app_runtime.log"
ICON_PATH = BASE_DIR / "favicon.ico"
VIEWER_EXE_NAME = "viewer.exe"

# 默认超参数
DEFAULT_MODEL_PATH = './models/yolo26x.onnx'
DEFAULT_INFERENCE_SIZE = 640
DEFAULT_BATCH_SIZE = 8
DEFAULT_NMS_IOU_THRESHOLD = 0.45
DEFAULT_TRACK_IOU_THRESHOLD = 0.3
DEFAULT_TRACK_DIST_RATIO = 0.5
DEFAULT_MOVEMENT_RELATIVE_THRESHOLD = 0.02
DEFAULT_MOVEMENT_STABLE_SECONDS = 5.0
FILENAME_SANITIZE_REGEX = re.compile(r'\s+')
FILENAME_INVALID_CHARS = r'<>:"/|?*'

# COCO 80 类 英文到中文的映射字典
COCO_CLASS_MAPPING = {
    'person': '人', 'bicycle': '自行车', 'car': '小车', 'motorcycle': '摩托车',
    'airplane': '飞机', 'bus': '客车', 'train': '火车', 'truck': '货车', 'boat': '船',
    'traffic light': '交通灯', 'fire hydrant': '消防栓', 'stop sign': '停车标志',
    'parking meter': '停车计时器', 'bench': '长椅', 'bird': '鸟', 'cat': '猫', 'dog': '狗',
    'horse': '马', 'sheep': '羊', 'cow': '牛', 'elephant': '大象', 'bear': '熊',
    'zebra': '斑马', 'giraffe': '长颈鹿', 'backpack': '背包', 'umbrella': '雨伞',
    'handbag': '手提包', 'tie': '领带', 'suitcase': '行李箱', 'frisbee': '飞盘',
    'skis': '滑雪板', 'snowboard': '滑雪板', 'sports ball': '球类', 'kite': '风筝',
    'baseball bat': '棒球棒', 'baseball glove': '棒球手套', 'skateboard': '滑板',
    'surfboard': '冲浪板', 'tennis racket': '网球拍', 'bottle': '瓶子',
    'wine glass': '酒杯', 'cup': '杯子', 'fork': '叉子', 'knife': '刀', 'spoon': '勺子',
    'bowl': '碗', 'banana': '香蕉', 'apple': '苹果', 'sandwich': '三明治', 'orange': '橙子',
    'broccoli': '西兰花', 'carrot': '胡萝卜', 'hot dog': '热狗', 'pizza': '披萨',
    'donut': '甜甜圈', 'cake': '蛋糕', 'chair': '椅子', 'couch': '沙发', 'potted plant': '盆栽',
    'bed': '床', 'dining table': '餐桌', 'toilet': '马桶', 'tv': '电视', 'laptop': '笔记本电脑',
    'mouse': '鼠标', 'remote': '遥控器', 'keyboard': '键盘', 'cell phone': '手机',
    'microwave': '微波炉', 'oven': '烤箱', 'toaster': '烤面包机', 'sink': '水槽',
    'refrigerator': '冰箱', 'book': '书', 'clock': '时钟', 'vase': '花瓶', 'scissors': '剪刀',
    'teddy bear': '泰迪熊', 'hair drier': '吹风机', 'toothbrush': '牙刷'
}
COCO_CLASSES = list(COCO_CLASS_MAPPING.keys())

# 用于绘制边界框的颜色池
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 255),
    (255, 128, 0), (255, 0, 128), (0, 255, 128), (128, 255, 0), (128, 0, 255), (0, 128, 255)
]
COLORS_COUNT = len(COLORS)

# ================= PyAV 工具函数 =================
def is_valid_frame(arr):
    if arr is None or arr.size == 0: return False
    std_val = float(arr.std())
    if std_val <= 5.0: return False
    if std_val >= 18.0: return True
    if arr.ndim == 3 and arr.shape[2] == 3:
        r_mean = float(arr[:,:,0].mean())
        g_mean = float(arr[:,:,1].mean())
        b_mean = float(arr[:,:,2].mean())
        if (abs(r_mean - g_mean) < 3.0 and abs(g_mean - b_mean) < 3.0 and 90 < r_mean < 170):
            return False
    return True

def safe_to_bgr(frame):
    if frame is None: return None
    for fmt, cvt_code in [("bgr24", None), ("yuv420p", cv2.COLOR_YUV2BGR_I420), ("rgb24", -1)]:
        try:
            arr = frame.to_ndarray(format=fmt)
            if arr is not None and arr.size > 0:
                if cvt_code is None: return arr
                elif cvt_code == -1: return arr[:, :, ::-1].copy()
                else: return cv2.cvtColor(arr, cvt_code)
        except Exception: pass
    return None

def pyav_frames(container, stream):
    it = container.demux(stream)
    while True:
        try:
            packet = next(it)
        except StopIteration: break
        except Exception: break
        try:
            frames = packet.decode()
        except Exception: continue
        for f in frames: yield f

def get_thread_type(stream):
    try:
        codec_name = stream.codec_context.codec.name.lower()
        if 'hevc' in codec_name or 'h265' in codec_name: return "NONE"
    except Exception: pass
    return "AUTO"

def read_first_frame(path, max_try=5000):
    if PYAV_AVAILABLE:
        c = None
        try:
            c = av.open(path)
            st = c.streams.video[0]
            st.thread_type = get_thread_type(st)
            is_hevc = False
            try:
                codec_name = st.codec_context.codec.name.lower()
                if 'hevc' in codec_name or 'h265' in codec_name: is_hevc = True
            except: pass
            preheat_frames = 15 if is_hevc else 0
            n = 0
            for f in pyav_frames(c, st):
                n += 1
                if n <= preheat_frames: continue
                arr = safe_to_bgr(f)
                if arr is not None and is_valid_frame(arr): return arr, 'PyAV'
                if n >= max_try + preheat_frames: break
        except Exception as e:
            print(f"[PyAV] 打开失败: {e}")
        finally:
            try:
                if c is not None: c.close()
            except: pass
    cap = cv2.VideoCapture(path)
    try:
        if cap.isOpened():
            for _ in range(max_try):
                ret, frame = cap.read()
                if ret and frame is not None and is_valid_frame(frame): return frame, 'OpenCV'
                if not cap.grab(): break
    finally:
        cap.release()
    return None, None

# ================= 辅助函数 =================
def sanitize_filename(filename: str) -> str:
    cleaned = "".join(c for c in filename if unicodedata.category(c) not in ("Cc", "Cf") and c not in FILENAME_INVALID_CHARS)
    cleaned = FILENAME_SANITIZE_REGEX.sub('_', cleaned.strip())
    return cleaned[:100] or "unnamed"

def cv2_to_qimage(cv_img: np.ndarray) -> QImage:
    """将 OpenCV 的 BGR 图像转换为 Qt 的 QImage 格式"""
    if cv_img is None or cv_img.size == 0: return QImage()
    rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    return QImage(rgb_image.data.tobytes(), w, h, bytes_per_line, QImage.Format_RGB888).copy()

def preprocess_batch(frames: List[np.ndarray], input_size: int = 640):
    """YOLO 图像预处理：Letterbox 缩放与填充"""
    batch_tensors = []
    scales, dws, dhs = [], [], []
    for img in frames:
        h, w = img.shape[:2]
        scale = min(input_size / w, input_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        img_padded = np.full((input_size, input_size, 3), 114, dtype=np.float32)
        dw = (input_size - new_w) // 2
        dh = (input_size - new_h) // 2
        img_padded[dh:dh+new_h, dw:dw+new_w, :] = img_resized
        img_tensor = np.transpose(img_padded / 255.0, (2, 0, 1))
        batch_tensors.append(img_tensor)
        scales.append(scale)
        dws.append(dw)
        dhs.append(dh)
    batch_4d = np.stack(batch_tensors, axis=0).astype(np.float32)
    batch_4d = np.ascontiguousarray(batch_4d)
    return batch_4d, scales, dws, dhs

# ================= 自适应批量后处理函数 =================
def postprocess_yolo26_batch(output: np.ndarray, img_shapes: List[Tuple[int, int]],
                             input_size: int, scales: List[float], dws: List[float], dhs: List[float],
                             conf_thres: float = 0.1,
                             iou_thres: float = DEFAULT_NMS_IOU_THRESHOLD) -> List[List[Dict[str, Any]]]:
    """自适应批量后处理函数"""
    batch_size = output.shape[0]
    batch_results = []
    
    if output.ndim == 3:
        is_standard_format = (output.shape[1] == 84 and output.shape[2] == 8400)
    else:
        is_standard_format = False
        
    for b in range(batch_size):
        img_h, img_w = img_shapes[b]
        scale = scales[b]
        dw = dws[b]
        dh = dhs[b]
        frame_dets = []
        
        if is_standard_format:
            predictions = output[b].T
            boxes_xywh = predictions[:, :4]
            class_probs = predictions[:, 4:]
            scores = class_probs.max(axis=1)
            class_ids = class_probs.argmax(axis=1)
            valid_mask = scores > conf_thres
            b_boxes_xywh = boxes_xywh[valid_mask]
            b_scores = scores[valid_mask]
            b_class_ids = class_ids[valid_mask]
            if len(b_boxes_xywh) > 0:
                x1 = b_boxes_xywh[:, 0] - b_boxes_xywh[:, 2] / 2
                y1 = b_boxes_xywh[:, 1] - b_boxes_xywh[:, 3] / 2
                x2 = b_boxes_xywh[:, 0] + b_boxes_xywh[:, 2] / 2
                y2 = b_boxes_xywh[:, 1] + b_boxes_xywh[:, 3] / 2
                x1 = np.clip((x1 - dw) / scale, 0, img_w)
                y1 = np.clip((y1 - dh) / scale, 0, img_h)
                x2 = np.clip((x2 - dw) / scale, 0, img_w)
                y2 = np.clip((y2 - dh) / scale, 0, img_h)
                boxes_for_nms = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
                indices = cv2.dnn.NMSBoxes(
                    bboxes=boxes_for_nms, scores=b_scores.tolist(),
                    score_threshold=conf_thres, nms_threshold=iou_thres
                )
                if indices is not None and len(indices) > 0:
                    keep = indices.flatten()
                    for i in keep:
                        cid = int(b_class_ids[i])
                        cname = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else 'unknown'
                        frame_dets.append({
                            'x1': int(x1[i]), 'y1': int(y1[i]), 'x2': int(x2[i]), 'y2': int(y2[i]),
                            'score': float(b_scores[i]), 'class_id': cid, 'class_name': cname,
                            'class_cn': COCO_CLASS_MAPPING.get(cname, cname)
                        })
        else:
            predictions = output[b]
            for pred in predictions:
                x1_onnx, y1_onnx, x2_onnx, y2_onnx, score, class_id = pred
                if score < conf_thres or class_id < 0: continue
                orig_x1 = np.clip((x1_onnx - dw) / scale, 0, img_w)
                orig_y1 = np.clip((y1_onnx - dh) / scale, 0, img_h)
                orig_x2 = np.clip((x2_onnx - dw) / scale, 0, img_w)
                orig_y2 = np.clip((y2_onnx - dh) / scale, 0, img_h)
                if orig_x2 <= orig_x1 or orig_y2 <= orig_y1: continue
                cid = int(class_id)
                cname = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else 'unknown'
                frame_dets.append({
                    'x1': int(orig_x1), 'y1': int(orig_y1),
                    'x2': int(orig_x2), 'y2': int(orig_y2),
                    'score': float(score), 'class_id': cid, 'class_name': cname,
                    'class_cn': COCO_CLASS_MAPPING.get(cname, cname)
                })
        batch_results.append(frame_dets)
    return batch_results

# ================= GPU 设备选择对话框 =================
class GPUDeviceDialog(QDialog):
    def __init__(self, parent, gpu_devices: List[Tuple[int, str]], default_idx: int = 0):
        super().__init__(parent)
        self.gpu_devices = gpu_devices
        self.setWindowTitle("选择推理设备")
        self.resize(550, 450)
        self.setModal(True)

        layout = QVBoxLayout(self)
        title_label = QLabel("请选择用于 ONNX 推理的设备：")
        title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title_label)

        self.device_list = QListWidget()
        self.device_list.setStyleSheet("""
            QListWidget { font-size: 13px; padding: 5px; border: 1px solid #ccc; border-radius: 3px; }
            QListWidget::item:selected { background-color: #0078D4; color: white; }
            QListWidget::item:hover { background-color: #E5F3FF; }
        """)
        for idx, (device_id, device_name) in enumerate(gpu_devices):
            item = QListWidgetItem(device_name)
            self.device_list.addItem(item)
        self.device_list.setCurrentRow(default_idx)
        layout.addWidget(self.device_list)

        tip_label = QLabel("提示：建议选数值小（速度快）的设备。\n如果是CPU或集显，set.ini中的batch_size 要设为1")
        tip_label.setStyleSheet("color: #666; font-size: 12px; margin-top: 5px;")
        tip_label.setWordWrap(True)
        layout.addWidget(tip_label)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self.ok_btn = QPushButton("确定")
        self.ok_btn.setMinimumWidth(120)
        self.ok_btn.setDefault(True)
        self.ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.ok_btn)
        layout.addLayout(btn_layout)

    def get_selected_device_id(self) -> int:
        row = self.device_list.currentRow()
        if 0 <= row < len(self.gpu_devices):
            return self.gpu_devices[row][0]
        return -1

# ================= 自定义控件 =================
class ClickableLabel(QLabel):
    clicked = Signal(QPoint)
    right_clicked = Signal()
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(event.position().toPoint())
        elif event.button() == Qt.RightButton:
            self.right_clicked.emit()
        super().mousePressEvent(event)

# ================= 检测区域（矩形裁剪）对话框 =================
class CropRectDialog(QDialog):
    def __init__(self, parent, frame):
        super().__init__(parent)
        self.setWindowTitle("设置检测区域")
        self.resize(800, 600)
        self.frame = frame.copy()
        self.h, self.w = self.frame.shape[:2]
        self.start_pt = None
        self.end_pt = None
        self.is_drawing = False
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.pixmap = None

        self.image_label = ClickableLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")
        self.image_label.setMinimumSize(0, 0)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.mousePressEvent = self._on_mouse_press
        self.image_label.mouseMoveEvent = self._on_mouse_move
        self.image_label.mouseReleaseEvent = self._on_mouse_release
        self.setMinimumSize(400, 300)

        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label)
        btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("确认检测区域")
        self.reset_btn = QPushButton("重置")
        self.cancel_btn = QPushButton("取消")
        self.confirm_btn.clicked.connect(self.accept)
        self.reset_btn.clicked.connect(self.reset_rect)
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)
        self.update_display()

    def update_display(self):
        label_rect = self.image_label.contentsRect()
        label_w, label_h = label_rect.width(), label_rect.height()
        if label_w <= 1 or label_h <= 1: return
        self.scale = min(label_w / self.w, label_h / self.h)
        new_w, new_h = int(self.w * self.scale), int(self.h * self.scale)
        resized = cv2.resize(self.frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        self.pixmap = QPixmap.fromImage(cv2_to_qimage(resized))
        self.offset_x = (label_w - new_w) // 2
        self.offset_y = (label_h - new_h) // 2
        self.redraw_rect()

    def redraw_rect(self):
        canvas = QPixmap(self.image_label.contentsRect().size())
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, self.pixmap)
        if self.start_pt and self.end_pt:
            x1 = int(self.start_pt[0] * self.scale + self.offset_x)
            y1 = int(self.start_pt[1] * self.scale + self.offset_y)
            x2 = int(self.end_pt[0] * self.scale + self.offset_x)
            y2 = int(self.end_pt[1] * self.scale + self.offset_y)
            pen = QPen(QColor("cyan"), 3, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 255, 255, 40))
            painter.drawRect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            painter.setPen(QColor("yellow"))
            painter.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
            w_img = abs(self.end_pt[0] - self.start_pt[0])
            h_img = abs(self.end_pt[1] - self.start_pt[1])
            painter.drawText(min(x1, x2) + 5, min(y1, y2) - 5, f"检测区域: {int(w_img)}x{int(h_img)}")
        painter.end()
        self.image_label.setPixmap(canvas)

    def _get_img_coords(self, pos):
        return ((pos.x() - self.offset_x) / self.scale, (pos.y() - self.offset_y) / self.scale)

    def _on_mouse_press(self, event):
        if event.button() == Qt.LeftButton:
            self.start_pt = self._get_img_coords(event.position().toPoint())
            self.end_pt = self.start_pt
            self.is_drawing = True
        elif event.button() == Qt.RightButton:
            self.reset_rect()

    def _on_mouse_move(self, event):
        if self.is_drawing:
            self.end_pt = self._get_img_coords(event.position().toPoint())
            self.redraw_rect()

    def _on_mouse_release(self, event):
        if event.button() == Qt.LeftButton:
            self.is_drawing = False

    def reset_rect(self):
        self.start_pt = None
        self.end_pt = None
        self.redraw_rect()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(50, self.update_display)

    def get_crop_rect(self):
        if not self.start_pt or not self.end_pt: return None
        x1 = int(min(self.start_pt[0], self.end_pt[0]))
        y1 = int(min(self.start_pt[1], self.end_pt[1]))
        x2 = int(max(self.start_pt[0], self.end_pt[0]))
        y2 = int(max(self.start_pt[1], self.end_pt[1]))
        if (x2 - x1) < 100 or (y2 - y1) < 100: return None
        return (x1, y1, x2, y2)

# ================= 更多设置 (set.ini) 修改对话框 =================
class SettingsDialog(QDialog):
    """set.ini 参数修改对话框：确认后写入配置文件并立即生效，取消则保持原参数"""
    def __init__(self, parent: QWidget, current: Dict[str, Any], allow_model_change: bool = True):
        super().__init__(parent)
        self.setWindowTitle("更多设置 - 修改 set.ini（保存后立即生效，无需重启）")
        self.setMinimumWidth(620)
        self._values: Optional[Dict[str, Any]] = None

        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        # 模型路径单独一行（带浏览按钮）
        self.model_path_edit = QLineEdit(str(current['model_path']))
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_path_edit)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._browse_model)
        model_row.addWidget(browse_btn)
        grid.addWidget(QLabel("模型文件路径:"), 0, 0)
        grid.addLayout(model_row, 0, 1)
        model_hint = QLabel("model_path | .onnx 模型文件，修改后自动重新加载")
        model_hint.setStyleSheet("color: gray;")
        grid.addWidget(model_hint, 0, 2)

        if not allow_model_change:
            self.model_path_edit.setEnabled(False)
            browse_btn.setEnabled(False)
            model_hint.setText("处理/加载进行中，暂不可修改模型路径")

        self.edits: Dict[str, QLineEdit] = {'model_path': self.model_path_edit}

        fields = [
            ('nms_iou_threshold', "NMS IoU 阈值:", "0.0-1.0 | 越小越容易合并重叠检测框"),
            ('inference_size', "推理尺寸:", "320-1280 | 建议 32 的倍数，越大小目标越准但越慢"),
            ('batch_size', "批处理大小:", "≥1 | CPU 模式开始处理时强制为 1"),
            ('movement_relative_threshold', "移动判定相对阈值:", ">0 | 相对目标宽高的比例，如 0.02 = 2%"),
            ('movement_stable_seconds', "静止冷却时间(秒):", "≥0 | 静止该时长后再次移动才触发新截图"),
            ('track_iou_threshold', "跟踪 IoU 阈值:", "0.0-1.0 | 相邻帧目标匹配的 IoU 阈值"),
            ('track_dist_ratio', "跟踪距离容差比例:", ">0 | IoU 匹配失败时的中心点距离容差"),
        ]

        for row, (key, label, hint) in enumerate(fields, start=1):
            edit = QLineEdit(str(current[key]))
            self.edits[key] = edit
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            hint_label = QLabel(hint)
            hint_label.setStyleSheet("color: gray;")
            grid.addWidget(hint_label, row, 2)

        layout.addLayout(grid)

        btn_layout = QHBoxLayout()
        confirm_btn = QPushButton("确认（保存并生效）")
        cancel_btn = QPushButton("取消")
        confirm_btn.clicked.connect(self._on_confirm)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addStretch(1)
        btn_layout.addWidget(confirm_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择模型文件", self.model_path_edit.text(),
                                              "ONNX 模型 (*.onnx);;所有文件 (*.*)")
        if path:
            self.model_path_edit.setText(path)

    def _on_confirm(self):
        """校验输入，全部合法才接受；否则提示并停留在对话框"""
        try:
            model_path = self.edits['model_path'].text().strip()
            if not model_path: raise ValueError("模型文件路径不能为空")
            nms = float(self.edits['nms_iou_threshold'].text())
            if not 0.0 <= nms <= 1.0: raise ValueError("NMS IoU 阈值必须在 0.0-1.0 之间")
            imgsz = int(self.edits['inference_size'].text())
            if not 320 <= imgsz <= 1280: raise ValueError("推理尺寸必须在 320-1280 之间")
            batch = int(self.edits['batch_size'].text())
            if batch < 1: raise ValueError("批处理大小必须 ≥1")
            move_rel = float(self.edits['movement_relative_threshold'].text())
            if move_rel <= 0: raise ValueError("移动判定相对阈值必须 >0")
            stable = float(self.edits['movement_stable_seconds'].text())
            if stable < 0: raise ValueError("静止冷却时间必须 ≥0")
            track_iou = float(self.edits['track_iou_threshold'].text())
            if not 0.0 <= track_iou <= 1.0: raise ValueError("跟踪 IoU 阈值必须在 0.0-1.0 之间")
            dist_ratio = float(self.edits['track_dist_ratio'].text())
            if dist_ratio <= 0: raise ValueError("跟踪距离容差比例必须 >0")
        except ValueError as e:
            QMessageBox.warning(self, "参数错误", f"请检查输入参数：\n{e}")
            return

        self._values = {
            'model_path': model_path, 'nms_iou_threshold': nms, 'inference_size': imgsz,
            'batch_size': batch, 'movement_relative_threshold': move_rel,
            'movement_stable_seconds': stable, 'track_iou_threshold': track_iou,
            'track_dist_ratio': dist_ratio
        }
        self.accept()

    def get_values(self) -> Optional[Dict[str, Any]]:
        return self._values

# ================= 关注区域 (ROI) 多边形选择对话框 =================
class ROIDialog(QDialog):
    def __init__(self, parent, frame, crop_rect=None):
        super().__init__(parent)
        self.setWindowTitle("选择关注区域 (ROI)")
        self.resize(800, 600)
        self.frame = frame.copy()
        self.h, self.w = self.frame.shape[:2]
        self.points_orig = []
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.pixmap = None
        self.crop_rect = crop_rect

        self.image_label = ClickableLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")
        self.image_label.clicked.connect(self._on_image_click)
        self.image_label.right_clicked.connect(self._on_image_right_click)
        self.image_label.setMinimumSize(0, 0)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(400, 300)

        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label)
        btn_layout = QHBoxLayout()
        self.confirm_btn = QPushButton("确认")
        self.reset_btn = QPushButton("重置")
        self.cancel_btn = QPushButton("取消")
        self.confirm_btn.clicked.connect(self.accept)
        self.reset_btn.clicked.connect(self.reset)
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.confirm_btn)
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)
        self.update_display()

    def update_display(self):
        label_rect = self.image_label.contentsRect()
        label_w, label_h = label_rect.width(), label_rect.height()
        if label_w <= 1 or label_h <= 1: return
        scale_w = label_w / self.w
        scale_h = label_h / self.h
        self.scale = min(scale_w, scale_h)
        new_w = int(self.w * self.scale)
        new_h = int(self.h * self.scale)
        resized = cv2.resize(self.frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        qimg = cv2_to_qimage(resized)
        self.pixmap = QPixmap.fromImage(qimg)
        self.offset_x = (label_w - new_w) // 2
        self.offset_y = (label_h - new_h) // 2
        canvas = QPixmap(label_w, label_h)
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, self.pixmap)
        painter.end()
        self.image_label.setPixmap(canvas)
        self.redraw_roi()

    def redraw_roi(self):
        if not hasattr(self, 'pixmap') or self.pixmap.isNull(): return
        label_rect = self.image_label.contentsRect()
        canvas = QPixmap(label_rect.width(), label_rect.height())
        canvas.fill(Qt.black)
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, self.pixmap)
        if self.crop_rect is not None:
            x1, y1, x2, y2 = self.crop_rect
            lx1 = int(x1 * self.scale + self.offset_x)
            ly1 = int(y1 * self.scale + self.offset_y)
            lx2 = int(x2 * self.scale + self.offset_x)
            ly2 = int(y2 * self.scale + self.offset_y)
            pen = QPen(QColor("cyan"), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 255, 255, 30))
            painter.drawRect(lx1, ly1, lx2 - lx1, ly2 - ly1)
            painter.setPen(QColor("cyan"))
            painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
            painter.drawText(lx1 + 5, ly1 - 5, "检测区域")
        if len(self.points_orig) >= 1:
            points_on_label = [QPoint(int(x * self.scale + self.offset_x), int(y * self.scale + self.offset_y)) for x, y in self.points_orig]
            pen = QPen(QColor("lime"), 2)
            painter.setPen(pen)
            for i in range(len(points_on_label) - 1):
                painter.drawLine(points_on_label[i], points_on_label[i + 1])
            if len(points_on_label) >= 3:
                pen.setStyle(Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(points_on_label[-1], points_on_label[0])
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("red"))
            for pt in points_on_label:
                painter.drawEllipse(pt, 4, 4)
        painter.end()
        self.image_label.setPixmap(canvas)

    def _on_image_click(self, pos: QPoint):
        x_img = (pos.x() - self.offset_x) / self.scale
        y_img = (pos.y() - self.offset_y) / self.scale
        if 0 <= x_img < self.w and 0 <= y_img < self.h:
            self.points_orig.append((x_img, y_img))
            self.redraw_roi()

    def _on_image_right_click(self):
        if self.points_orig:
            self.points_orig.pop()
            self.redraw_roi()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(50, self.update_display)

    def reset(self):
        self.points_orig.clear()
        self.redraw_roi()

    def get_roi(self):
        if len(self.points_orig) < 3: return None
        return np.array([(int(round(x)), int(round(y))) for x, y in self.points_orig], dtype=np.int32)

# ================= 主窗口 =================
class MainWindow(QMainWindow):
    show_gpu_dialog_signal = Signal()
    buttons_signal = Signal(bool, bool, bool)
    processing_finished_signal = Signal(str)
    model_loaded_signal = Signal(bool)
    log_signal = Signal(str)
    status_signal = Signal(str)
    progress_signal = Signal(int)
    fps_signal = Signal(float)
    targets_signal = Signal(int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频目标检测截图工具（onnx模型版）V3.1 by geckotao")
        self.resize(1200, 800)
        if ICON_PATH.exists(): self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.class_names = {i: name for i, name in enumerate(COCO_CLASSES)}
        self.CHINESE_TO_ENGLISH = {v: k for k, v in COCO_CLASS_MAPPING.items()}
        self.class_checkboxes = []
        LOG_DIR.mkdir(exist_ok=True)
        with open(LOG_FILE_PATH, "w", encoding="utf-8") as f: pass

        self.onnx_session = None
        self.onnx_input_name = None
        self.onnx_input_shape = None
        self._model_loaded = False

        self._preview_active = False
        self.paused = False
        self.pause_event = threading.Event()
        self.stopped = False
        self.file_paths = []
        self.save_folder = ""
        self.roi = None
        self.crop_rect = None
        self._processing_finished_normally = False
        self._generated_screenshot_paths = []

        self._stats_lock = threading.Lock()
        self._paths_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._stats = {'fps': 0.0, 'total_targets': 0, 'targets_by_class': {}}
        self._progress_current = 0
        self._progress_total = 1
        self._processing_file_index = -1
        self._total_files = 1
        self._model_load_triggered = False

        self._preview_queue = queue.Queue(maxsize=10)
        self.save_queue = queue.Queue(maxsize=500)

        self._gpu_device_id = 0
        self._gpu_device_chosen = False
        self._gpu_devices = []
        self._test_input_name = 'images'
        self.process_thread = None

        self.save_thread = threading.Thread(target=self._save_worker, daemon=True)
        self.save_thread.start()
        self.setup_ui()
        self.load_configuration()

        self.show_gpu_dialog_signal.connect(self._show_gpu_device_dialog)
        self.log_signal.connect(self._update_log_ui)
        self.status_signal.connect(self._update_status_ui)
        self.progress_signal.connect(self._update_progress_ui)
        self.fps_signal.connect(self._update_fps_ui)
        self.targets_signal.connect(self._update_targets_ui)
        self.buttons_signal.connect(self._update_buttons_ui)

        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self.update_stats_periodically)
        self.stats_timer.start(500)
        self.preview_timer = QTimer()
        self.preview_timer.timeout.connect(self._update_preview_display)
        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self._update_progress_bar)
        self.progress_timer.start(100)
        self.model_loaded_signal.connect(self.on_model_loaded)
        self.processing_finished_signal.connect(self.on_processing_finished)

    def _update_log_ui(self, message: str):
        if hasattr(self, 'log_text') and self.log_text:
            self.log_text.append(message)
            self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())

    def _update_status_ui(self, text: str):
        if hasattr(self, 'status_label') and self.status_label: self.status_label.setText(text)

    def _update_progress_ui(self, value: int):
        if hasattr(self, 'progress_bar') and self.progress_bar: self.progress_bar.setValue(value)

    def _update_fps_ui(self, fps: float):
        if hasattr(self, 'fps_label') and self.fps_label: self.fps_label.setText(f"FPS(每秒处理帧数): {fps:.1f}")

    def _update_targets_ui(self, targets: int):
        if hasattr(self, 'targets_label') and self.targets_label: self.targets_label.setText(f"截图数（未去重）: {targets}")

    def _update_buttons_ui(self, start_en: bool, pause_en: bool, stop_en: bool):
        if hasattr(self, 'start_button'): self.start_button.setEnabled(start_en)
        if hasattr(self, 'pause_button'): self.pause_button.setEnabled(pause_en)
        if hasattr(self, 'stop_button'): self.stop_button.setEnabled(stop_en)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, '_model_load_triggered', False):
            self._model_load_triggered = True
            QTimer.singleShot(50, self.start_model_loading)

    def start_model_loading(self):
        if not ONNX_AVAILABLE:
            self.update_status("环境错误：未安装 onnxruntime")
            self.buttons_signal.emit(False, False, False)
            return
        self.update_status("正在探测 GPU 设备...")
        self.buttons_signal.emit(False, False, False)
        available_providers = ort.get_available_providers()
        if 'DmlExecutionProvider' in available_providers:
            self._gpu_devices = self._get_directml_devices()
            self._gpu_device_chosen = False
            self._gpu_device_id = 0
            self._show_gpu_device_dialog()
        else:
            self._gpu_devices = [(-1, f"默认使用 CPU (尺寸:{self.INFERENCE_SIZE})")]
            self._gpu_device_id = -1
            self.log_message("未检测到 DirectML，将直接使用 CPU 推理")
        self.update_status("模型加载中...")
        self.log_message("开始加载 ONNX 模型...")
        threading.Thread(target=self._load_in_thread, daemon=True).start()

    def _get_directml_devices(self) -> List[Tuple[int, str]]:
        devices = []
        if sys.platform != 'win32': return devices
        size = getattr(self, 'INFERENCE_SIZE', DEFAULT_INFERENCE_SIZE)
        self.log_message(f"正在使用统一的 INFERENCE_SIZE={size} 进行 CPU 与 GPU 速度测试...")
        test_input = np.random.randn(1, 3, size, size).astype(np.float32)
        cpu_times = []
        try:
            self.log_message("正在测试 CPU 推理速度...")
            cpu_session = ort.InferenceSession(self.MODEL_PATH, providers=['CPUExecutionProvider'])
            cpu_input_name = cpu_session.get_inputs()[0].name
            for _ in range(3):
                start_t = time.time()
                cpu_session.run(None, {cpu_input_name: test_input})
                cpu_times.append((time.time() - start_t) * 1000)
            del cpu_session
            import gc; gc.collect()
        except Exception as e:
            self.log_message(f"CPU 测试异常: {e}")
        if cpu_times:
            avg_cpu = sum(cpu_times) / len(cpu_times)
            devices.append((-1, f"CPU (尺寸:{size}，测试耗时：{avg_cpu:.0f}ms)"))
        for device_id in range(2):
            test_session = None
            try:
                test_session = ort.InferenceSession(self.MODEL_PATH, providers=['DmlExecutionProvider'], provider_options=[{'device_id': device_id}])
                actual_providers = test_session.get_providers()
                if 'DmlExecutionProvider' in actual_providers:
                    input_name = test_session.get_inputs()[0].name
                    self._test_input_name = input_name
                    inference_times = []
                    for _ in range(3):
                        start_infer = time.time()
                        test_session.run(None, {input_name: test_input})
                        inference_times.append((time.time() - start_infer) * 1000)
                    avg_infer_time = sum(inference_times) / len(inference_times)
                    device_name = f"GPU {device_id} (尺寸:{size}，测试耗时：{avg_infer_time:.0f}ms)"
                    devices.append((device_id, device_name))
            except Exception:
                break
            finally:
                if test_session is not None:
                    del test_session
                    import gc; gc.collect()
        if not devices:
            devices = [(-1, f"默认使用 CPU (尺寸:{size})")]
        return devices

    def _load_in_thread(self):
        try:
            success = self.load_model()
            self.model_loaded_signal.emit(success)
        except Exception as e:
            self.log_message(f"[模型加载异常] {e}")
            self.model_loaded_signal.emit(False)

    def _show_gpu_device_dialog(self):
        try:
            self.log_message("可用的推理设备（含速度测试）：")
            for device_id, gpu_name in self._gpu_devices: self.log_message(f"   {gpu_name}")
            default_idx = 0
            min_time = float('inf')
            for idx, (_, name) in enumerate(self._gpu_devices):
                match = re.search(r'(\d+)ms', name)
                if match:
                    t = int(match.group(1))
                    if t < min_time:
                        min_time = t
                        default_idx = idx
            dialog = GPUDeviceDialog(self, self._gpu_devices, default_idx)
            if dialog.exec():
                selected_id = dialog.get_selected_device_id()
                self._gpu_device_id = selected_id
                self.log_message(f"用户选择设备 ID {selected_id}")
            else:
                self._gpu_device_id = -1
                self.log_message("用户关闭对话框，默认使用 CPU 推理")
        except Exception as e:
            self.log_message(f"[对话框错误] {e}")
            self._gpu_device_id = -1
        finally:
            self._gpu_device_chosen = True

    def on_model_loaded(self, success: bool):
        if success:
            self._model_loaded = True
            self.update_status("模型加载完成，可开始处理")
            self.buttons_signal.emit(True, False, False)
            self.log_message("程序初始化完成")
        else:
            self.update_status("模型加载失败，请检查配置或重启程序")
            QMessageBox.critical(self, "模型加载失败", "YOLO26 ONNX 模型加载失败，请检查：\n1. 模型文件路径是否正确\n2. onnxruntime 是否安装\n3. DirectML 依赖是否完整")
            self.buttons_signal.emit(False, False, False)

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setAlignment(Qt.AlignTop)

        video_layout = QHBoxLayout()
        video_layout.addWidget(QLabel("选择视频文件:"))
        self.video_entry = QLineEdit()
        video_browse_btn = QPushButton("浏览")
        video_browse_btn.clicked.connect(self.select_video)
        video_layout.addWidget(self.video_entry)
        video_layout.addWidget(video_browse_btn)
        left_layout.addLayout(video_layout)

        save_layout = QHBoxLayout()
        save_layout.addWidget(QLabel("截图保存路径:"))
        self.save_path_entry = QLineEdit()
        save_browse_btn = QPushButton("浏览")
        save_browse_btn.clicked.connect(self.select_save_path)
        save_layout.addWidget(self.save_path_entry)
        save_layout.addWidget(save_browse_btn)
        left_layout.addLayout(save_layout)

        classes_group = QGroupBox("选择目标类别")
        classes_layout = QVBoxLayout()
        btn_layout = QHBoxLayout()
        select_all_btn = QPushButton("全选")
        select_all_btn.clicked.connect(self.select_all_classes)
        deselect_btn = QPushButton("取消已选")
        deselect_btn.clicked.connect(self.deselect_all_classes)
        btn_layout.addWidget(select_all_btn)
        btn_layout.addWidget(deselect_btn)
        classes_layout.addLayout(btn_layout)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        grid_layout = QGridLayout(scroll_content)
        self.class_checkboxes = []
        default_selected = {'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'}
        for i, (idx, name) in enumerate(self.class_names.items()):
            display = COCO_CLASS_MAPPING.get(name, name)
            cb = QCheckBox(display)
            cb.setChecked(name in default_selected)
            self.class_checkboxes.append(cb)
            row, col = divmod(i, 5)
            grid_layout.addWidget(cb, row, col)
        scroll_area.setWidget(scroll_content)
        classes_layout.addWidget(scroll_area)
        classes_group.setLayout(classes_layout)
        left_layout.addWidget(classes_group)

        options_group = QGroupBox("处理选项")
        options_layout = QGridLayout()
        options_layout.addWidget(QLabel("跳帧数:"), 0, 0)
        self.speed_entry = QLineEdit("23")
        options_layout.addWidget(self.speed_entry, 0, 1)
        options_layout.addWidget(QLabel("(1=逐帧，值越大越快)"), 0, 2)
        options_layout.addWidget(QLabel("置信度阈值:"), 1, 0)
        self.confidence_entry = QLineEdit("0.1")
        options_layout.addWidget(self.confidence_entry, 1, 1)
        options_layout.addWidget(QLabel("(0.0-1.0)"), 1, 2)
        self.only_moving_var = QCheckBox("只对移动目标截图")
        self.only_moving_var.setChecked(True)
        self.annotate_var = QCheckBox("在截图中标注目标")
        self.annotate_var.setChecked(True)
        options_layout.addWidget(self.only_moving_var, 2, 0)
        options_layout.addWidget(self.annotate_var, 2, 1)

        # ===== 检测区域（矩形裁剪）- 输入端放大 =====
        crop_layout = QHBoxLayout()
        self.crop_button = QPushButton("设置检测区域")
        self.crop_button.setToolTip("裁剪画面局部送入模型，提升小目标检测率\n"
                                   "⚠️ 检测区域必须大于待检测目标")
        self.crop_button.clicked.connect(self.select_crop_rect)
        self.crop_label = QLabel("未设置(全图检测)")
        self.crop_label.setStyleSheet("color: gray;")
        crop_layout.addWidget(self.crop_button)
        crop_layout.addWidget(self.crop_label)
        crop_layout.addStretch(1)
        options_layout.addLayout(crop_layout, 3, 0)


        # ===== 更多设置（set.ini） =====
        settings_layout = QHBoxLayout()
        self.more_settings_button = QPushButton("更多参数设置")
        self.more_settings_button.setToolTip("修改 set.ini 高级参数（模型路径、NMS、推理尺寸、批大小、移动/跟踪阈值）\n"
                                             "确认保存后立即生效，无需重启程序")
        self.more_settings_button.clicked.connect(self.open_settings_dialog)
        settings_layout.addWidget(self.more_settings_button)
        settings_layout.addStretch(1)
        options_layout.addLayout(settings_layout, 3, 1)

        # ===== 关注区域 ROI（多边形）- 输出端过滤 =====
        roi_layout = QHBoxLayout()
        self.roi_button = QPushButton("选取关注区域")
        self.roi_button.setToolTip("只保留中心点在 ROI 多边形内的检测结果\n"
                                  "用于排除边缘干扰、不规则区域过滤")
        self.roi_button.clicked.connect(self.select_roi)
        self.roi_label = QLabel("未选取关注区域")
        self.roi_label.setStyleSheet("color: gray;")
        roi_layout.addWidget(self.roi_button)
        roi_layout.addWidget(self.roi_label)
        roi_layout.addStretch(1)
        options_layout.addLayout(roi_layout, 4, 0)

        preview_layout = QHBoxLayout()
        self.preview_button = QPushButton("开启实时预览")
        self.preview_button.clicked.connect(self.toggle_preview)
        self.preview_status = QLabel("预览：关闭")
        self.preview_status.setStyleSheet("color: gray;")
        preview_layout.addWidget(self.preview_button)
        preview_layout.addWidget(self.preview_status)
        preview_layout.addStretch(1)
        options_layout.addLayout(preview_layout, 4, 1)

        # 统一按钮宽度，保证两列按钮左右边缘对齐
        for btn in (self.crop_button, self.roi_button, self.more_settings_button, self.preview_button):
            btn.setMinimumWidth(120)

        options_group.setLayout(options_layout)
        left_layout.addWidget(options_group)

        ctrl_layout = QHBoxLayout()
        self.start_button = QPushButton("开始处理")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_processing)
        self.pause_button = QPushButton("暂停处理")
        self.pause_button.clicked.connect(self.pause_processing)
        self.pause_button.setEnabled(False)
        self.stop_button = QPushButton("停止处理")
        self.stop_button.clicked.connect(self.stop_processing)
        self.stop_button.setEnabled(False)
        ctrl_layout.addWidget(self.start_button)
        ctrl_layout.addWidget(self.pause_button)
        ctrl_layout.addWidget(self.stop_button)
        left_layout.addLayout(ctrl_layout)

        stats_group = QGroupBox("实时统计")
        stats_layout = QVBoxLayout()
        self.fps_label = QLabel("FPS(每秒处理帧数): 0.0")
        self.targets_label = QLabel("截图总数（未去重）: 0")
        stats_layout.addWidget(self.fps_label)
        stats_layout.addWidget(self.targets_label)
        stats_group.setLayout(stats_layout)
        left_layout.addWidget(stats_group)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(6)
        right_layout.setContentsMargins(8, 8, 8, 8)
        self.right_layout = right_layout
        self._view_results_button = None
        self.status_label = QLabel("推理设备检测中...")
        self.status_label.setStyleSheet("color: #666; font-weight: bold;")
        right_layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        right_layout.addWidget(self.progress_bar)
        log_group = QGroupBox("处理日志")
        log_group.setFixedHeight(150)
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        right_layout.addWidget(log_group)
        preview_group = QGroupBox("实时预览（青色=检测区域 绿色=关注区域ROI）")
        preview_layout_widget = QVBoxLayout(preview_group)
        self.preview_label = QLabel("无实时预览画面")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(600, 400)
        self.preview_label.setStyleSheet("background-color: black; color: white;")
        preview_layout_widget.addWidget(self.preview_label)
        right_layout.addWidget(preview_group, stretch=1)

        main_layout.addWidget(left_widget, 1)
        main_layout.addWidget(right_widget, 2)

    def log_message(self, message: str):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        print(formatted)
        try:
            with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
        except Exception: pass
        self.log_signal.emit(formatted)

    def update_status(self, text: str):
        self.status_signal.emit(text)

    def _save_worker(self):
        while True:
            try:
                task = self.save_queue.get()
                if task is None: break
                image, save_path = task
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                ext = os.path.splitext(save_path)[1]
                if not ext: ext = '.jpg'
                ret, buffer = cv2.imencode(ext, image)
                if ret:
                    with open(save_path, 'wb') as f: f.write(buffer)
                self.save_queue.task_done()
            except Exception as e:
                self.log_message(f"[保存错误] {e}")

    def launch_result_viewer(self, task_file_path: str):
        try:
            is_compiled = getattr(sys, 'frozen', False) or "__compiled__" in globals() or "__compiled__" in dir()
            if is_compiled:
                viewer_exe = BASE_DIR / VIEWER_EXE_NAME
                if not viewer_exe.exists():
                    QMessageBox.critical(self, "错误", f"未找到 {VIEWER_EXE_NAME}！")
                    return
                cmd = [str(viewer_exe), "--task", task_file_path]
            else:
                viewer_py = BASE_DIR / "View_results.py"
                if not viewer_py.exists():
                    QMessageBox.critical(self, "错误", f"未找到 View_results.py！")
                    return
                cmd = [sys.executable, str(viewer_py), "--task", task_file_path]
            subprocess.Popen(cmd)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法启动结果查看器：\n{str(e)}")

    def load_configuration(self):
        """读取或创建 set.ini 配置文件"""
        config = configparser.ConfigParser()
        if not os.path.exists(CONFIG_PATH):
            config['Settings'] = {
                'model_path': DEFAULT_MODEL_PATH,
                'nms_iou_threshold': str(DEFAULT_NMS_IOU_THRESHOLD),
                'inference_size': str(DEFAULT_INFERENCE_SIZE),
                'batch_size': str(DEFAULT_BATCH_SIZE),
                'track_iou_threshold': str(DEFAULT_TRACK_IOU_THRESHOLD),
                'track_dist_ratio': str(DEFAULT_TRACK_DIST_RATIO),
                'movement_relative_threshold': str(DEFAULT_MOVEMENT_RELATIVE_THRESHOLD),
                'movement_stable_seconds': str(DEFAULT_MOVEMENT_STABLE_SECONDS)
            }
            try:
                with open(CONFIG_PATH, 'w', encoding='utf-8') as f: config.write(f)
                self.log_message(f"已创建默认配置文件 {CONFIG_PATH}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法创建配置文件：{e}")
                return False
        else:
            config.read(CONFIG_PATH, encoding='utf-8')

        self.MODEL_PATH = config.get('Settings', 'model_path', fallback=DEFAULT_MODEL_PATH)
        try: self.NMS_IOU_THRESHOLD = max(0.0, min(1.0, float(config.get('Settings', 'nms_iou_threshold', fallback=str(DEFAULT_NMS_IOU_THRESHOLD)))))
        except ValueError: self.NMS_IOU_THRESHOLD = DEFAULT_NMS_IOU_THRESHOLD
        try: self.INFERENCE_SIZE = max(320, min(1280, int(config.get('Settings', 'inference_size', fallback=str(DEFAULT_INFERENCE_SIZE)))))
        except ValueError: self.INFERENCE_SIZE = DEFAULT_INFERENCE_SIZE
        try: self.BATCH_SIZE = max(1, int(config.get('Settings', 'batch_size', fallback=str(DEFAULT_BATCH_SIZE))))
        except ValueError: self.BATCH_SIZE = DEFAULT_BATCH_SIZE
        try: self.TRACK_IOU_THRESHOLD = float(config.get('Settings', 'track_iou_threshold', fallback=str(DEFAULT_TRACK_IOU_THRESHOLD)))
        except ValueError: self.TRACK_IOU_THRESHOLD = DEFAULT_TRACK_IOU_THRESHOLD
        try: self.TRACK_DIST_RATIO = float(config.get('Settings', 'track_dist_ratio', fallback=str(DEFAULT_TRACK_DIST_RATIO)))
        except ValueError: self.TRACK_DIST_RATIO = DEFAULT_TRACK_DIST_RATIO
        try: self.MOVEMENT_RELATIVE_THRESHOLD = float(config.get('Settings', 'movement_relative_threshold', fallback=str(DEFAULT_MOVEMENT_RELATIVE_THRESHOLD)))
        except ValueError: self.MOVEMENT_RELATIVE_THRESHOLD = DEFAULT_MOVEMENT_RELATIVE_THRESHOLD
        try: self.MOVEMENT_STABLE_SECONDS = float(config.get('Settings', 'movement_stable_seconds', fallback=str(DEFAULT_MOVEMENT_STABLE_SECONDS)))
        except ValueError: self.MOVEMENT_STABLE_SECONDS = DEFAULT_MOVEMENT_STABLE_SECONDS
        self.log_message(f"配置文件读取成功：推理分辨率={self.INFERENCE_SIZE}, 批量大小={self.BATCH_SIZE}, NMS_IoU={self.NMS_IOU_THRESHOLD}")
        return True

    def load_model(self):
        if not ONNX_AVAILABLE:
            self.log_message("onnxruntime 未安装")
            return False
        try:
            if not os.path.exists(self.MODEL_PATH): raise FileNotFoundError(f"模型文件不存在：{self.MODEL_PATH}")
            self.log_message(f"ONNX Runtime 版本：{ort.__version__}")
            available_providers = ort.get_available_providers()
            self.log_message(f"发现执行提供器：{available_providers}")
            providers = []
            provider_options = []
            selected_device_id = -1
            selected_gpu_name = "CPU"
            if 'DmlExecutionProvider' in available_providers and self._gpu_device_id >= 0:
                selected_device_id = self._gpu_device_id
                if self._gpu_devices and selected_device_id < len(self._gpu_devices):
                    selected_gpu_name = self._gpu_devices[selected_device_id][1]
                else:
                    selected_gpu_name = f"GPU {selected_device_id}"
                self.log_message(f"尝试使用用户选择的设备: {selected_gpu_name} (ID: {selected_device_id})")
                try:
                    test_session = ort.InferenceSession(self.MODEL_PATH, providers=['DmlExecutionProvider'], provider_options=[{'device_id': selected_device_id}])
                    actual_providers = test_session.get_providers()
                    if 'DmlExecutionProvider' in actual_providers:
                        providers = ['DmlExecutionProvider']
                        provider_options = [{'device_id': selected_device_id}]
                        self.log_message(f"GPU ID {selected_device_id} 验证成功")
                    else: raise Exception(f"GPU ID {selected_device_id} 未成功使用 DirectML")
                    del test_session
                except Exception as e:
                    self.log_message(f"GPU ID {selected_device_id} 不可用：{str(e)[:100]}，回退到 CPU 推理")
                    providers = ['CPUExecutionProvider']
                    provider_options = [{}]
                    selected_gpu_name = "CPU"
                    selected_device_id = -1
            else:
                if 'CPUExecutionProvider' in available_providers:
                    providers = ['CPUExecutionProvider']
                    provider_options = [{}]
                    self.log_message("使用 CPU 推理")
                else:
                    self.log_message("错误：没有可用的执行提供器！")
                    return False
            self.onnx_session = ort.InferenceSession(self.MODEL_PATH, providers=providers, provider_options=provider_options if len(provider_options) == len(providers) else None)
            actual_providers = self.onnx_session.get_providers()
            if 'DmlExecutionProvider' in actual_providers:
                self.log_message("状态：GPU 加速已启用")
                self.log_message(f"使用GPU: ID {selected_device_id} ({selected_gpu_name})")
            else:
                self.log_message("状态：未使用 GPU 加速（CPU 推理）")
            input_info = self.onnx_session.get_inputs()[0]
            output_info = self.onnx_session.get_outputs()[0]
            self.onnx_input_name = input_info.name
            self.onnx_input_shape = input_info.shape
            self.log_message(f"模型【{self.MODEL_PATH}】加载成功")
            self.log_message(f"输入形状：{self.onnx_input_shape} | 输出形状：{output_info.shape}")
            return True
        except Exception as e:
            self.log_message(f"模型加载失败：{e}\n{traceback.format_exc()}")
            return False

    def select_video(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择视频文件", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.mpeg *.mpg *.m1v *.m2v *.vob *.ts *.m2ts *.mts *.ps);;所有文件 (*.*)")
        if paths:
            self.file_paths = paths
            display = ", ".join(paths[:2]) + f", ... (+{len(paths)-2})" if len(paths) > 3 else ", ".join(paths)
            self.video_entry.setText(display)
            self.log_message(f"已选择 {len(self.file_paths)} 个视频文件")

    def select_save_path(self):
        folder = QFileDialog.getExistingDirectory(self, "选择保存文件夹")
        if folder:
            self.save_folder = folder
            self.save_path_entry.setText(folder)
            try:
                test = os.path.join(folder, "test.tmp")
                open(test, 'w').close()
                os.remove(test)
                self.log_message("路径验证：具有写入权限，支持中文路径")
            except Exception as e:
                QMessageBox.warning(self, "权限警告", f"保存路径可能有问题：{e}")

    def select_all_classes(self):
        for cb in self.class_checkboxes: cb.setChecked(True)
        self.log_message("全选所有类别")

    def deselect_all_classes(self):
        for cb in self.class_checkboxes: cb.setChecked(False)
        self.log_message("取消已选目标")

    def toggle_preview(self):
        if not self.file_paths:
            self.log_message("请先选择视频文件")
            return
        if self._preview_active:
            self._preview_active = False
            self.preview_button.setText("开启实时预览")
            self.preview_status.setText("预览：关闭")
            self.preview_status.setStyleSheet("color: gray;")
            self.preview_label.setText("预览已关闭")
            self.preview_timer.stop()
            self.log_message("实时预览已关闭")
        else:
            self._preview_active = True
            self.preview_button.setText("关闭实时预览")
            self.preview_status.setText("预览：开启")
            self.preview_status.setStyleSheet("color: orange;")
            self.log_message("实时预览已开启")
            self.preview_timer.start(30)

    def _update_preview_display(self):
        if not self._preview_active: return
        try:
            item = self._preview_queue.get_nowait()
            if isinstance(item, tuple) and len(item) == 3:
                frame, frame_idx, annotate_info = item
                if frame is not None:
                    frame_copy = frame.copy()
                    if self.crop_rect is not None:
                        x1, y1, x2, y2 = self.crop_rect
                        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (255, 255, 0), 2)
                        cv2.putText(frame_copy, "Detection Zone", (x1, y1 - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    if self.roi is not None:
                        cv2.polylines(frame_copy, [self.roi], isClosed=True, color=(0, 255, 0), thickness=2)
                    for (x1, y1, x2, y2, class_display, score, is_saved) in annotate_info:
                        color = (0, 0, 255) if is_saved else (150, 150, 150)
                        cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
                        class_en = self.CHINESE_TO_ENGLISH.get(class_display, class_display)
                        text = f"{class_en} {score:.2f}"
                        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        text_x, text_y = x1, (y1 - 10 if y1 - 10 > 0 else y1 + text_h + 10)
                        bg_color = (0, 0, 255) if is_saved else (100, 100, 100)
                        cv2.rectangle(frame_copy, (text_x, text_y - text_h - 2), (text_x + text_w + 2), bg_color, -1)
                        cv2.putText(frame_copy, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    qimg = cv2_to_qimage(frame_copy)
                    pixmap = QPixmap.fromImage(qimg)
                    if not pixmap.isNull():
                        self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                    else:
                        self.preview_label.setText("预览图像无效")
            else:
                self.preview_label.setText("视频结束")
        except queue.Empty:
            pass
        except Exception as e:
            self.log_message(f"[预览错误] {e}")

    def select_crop_rect(self):
        if not self.file_paths:
            self.log_message("错误：请先选择视频文件"); return
        frame, backend = read_first_frame(self.file_paths[0])
        if frame is None:
            self.log_message("错误：无法读取视频有效首帧"); return
        self.log_message(f"检测区域首帧读取成功（后端: {backend}）")
        dialog = CropRectDialog(self, frame)
        if dialog.exec():
            rect = dialog.get_crop_rect()
            if rect:
                self.crop_rect = rect
                x1, y1, x2, y2 = rect
                self.crop_label.setText(f"已设置: [{x1},{y1}]-[{x2},{y2}]")
                self.crop_label.setStyleSheet("color: cyan; font-weight: bold;")
                self.crop_button.setText("取消检测区域")
                try: self.crop_button.clicked.disconnect()
                except: pass
                self.crop_button.clicked.connect(self.cancel_crop_rect)
                self.log_message(f"✅ 已设置检测区域: {rect}，将局部放大送入模型，小目标检测率将提升！")
            else:
                QMessageBox.warning(self, "无效", "检测区域太小（至少 100x100 像素）")
        else:
            self.log_message("检测区域选择已取消")

    def cancel_crop_rect(self):
        self.crop_rect = None
        self.crop_label.setText("未设置(全图检测)")
        self.crop_label.setStyleSheet("color: gray;")
        self.crop_button.setText("设置检测区域")
        try: self.crop_button.clicked.disconnect()
        except: pass
        self.crop_button.clicked.connect(self.select_crop_rect)
        self.log_message("已取消检测区域，恢复全图检测")

    def select_roi(self):
        if not self.file_paths:
            self.log_message("错误：请先选择视频文件")
            return
        frame, backend = read_first_frame(self.file_paths[0])
        if frame is None:
            self.log_message("错误：无法读取视频有效首帧")
            return
        self.log_message(f"ROI 首帧读取成功（后端: {backend}）")
        dialog = ROIDialog(self, frame, crop_rect=self.crop_rect)
        if dialog.exec():
            roi = dialog.get_roi()
            if roi is not None and len(roi) >= 3:
                area = cv2.contourArea(roi)
                if area > 1.0:
                    self.roi = roi
                    self.roi_label.setText("关注区域已设置")
                    self.roi_label.setStyleSheet("color: orange;")
                    self.roi_button.setText("取消关注区域")
                    try: self.roi_button.clicked.disconnect()
                    except: pass
                    self.roi_button.clicked.connect(self.cancel_roi)
                    self.log_message(f"成功设置 ROI，面积：{area:.1f} 像素")
                else:
                    QMessageBox.warning(self, "ROI 无效", "ROI 面积过小")
            else:
                QMessageBox.warning(self, "ROI 无效", "至少需要 3 个点")
        else:
            self.log_message("ROI 选择已取消")

    def cancel_roi(self):
        self.roi = None
        self.roi_label.setText("未选取关注区域")
        self.roi_label.setStyleSheet("color: gray;")
        self.roi_button.setText("选取关注区域")
        try: self.roi_button.clicked.disconnect()
        except: pass
        self.roi_button.clicked.connect(self.select_roi)
        self.log_message("已取消关注区域")

    # ===================== 更多参数设置对话框 =====================
    def open_settings_dialog(self):
        """打开 set.ini 参数修改对话框：确认则写入文件并热加载生效，取消则保持原参数"""
        current = {
            'model_path': self.MODEL_PATH,
            'nms_iou_threshold': self.NMS_IOU_THRESHOLD,
            'inference_size': self.INFERENCE_SIZE,
            'batch_size': self.BATCH_SIZE,
            'movement_relative_threshold': self.MOVEMENT_RELATIVE_THRESHOLD,
            'movement_stable_seconds': self.MOVEMENT_STABLE_SECONDS,
            'track_iou_threshold': self.TRACK_IOU_THRESHOLD,
            'track_dist_ratio': self.TRACK_DIST_RATIO,
        }
        
        # 处理/模型加载进行中（开始按钮被禁用）时不允许改模型路径
        allow_model_change = self.start_button.isEnabled()
        dialog = SettingsDialog(self, current, allow_model_change=allow_model_change)
        
        if not dialog.exec():
            self.log_message("已取消更多设置，参数保持不变")
            return
            
        values = dialog.get_values()
        if values is None: return
            
        old_model_path = self.MODEL_PATH
        old_inference_size = self.INFERENCE_SIZE
        
        config = configparser.ConfigParser()
        if os.path.exists(CONFIG_PATH):
            try: config.read(CONFIG_PATH, encoding='utf-8')
            except Exception: pass
            
        if not config.has_section('Settings'): config.add_section('Settings')
        for key, value in values.items(): config.set('Settings', key, str(value))
        
        try:
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f: config.write(f)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法保存配置文件：\n{e}")
            return
            
        # 重新读入运行参数，立即生效
        self.load_configuration()
        self.log_message("set.ini 已保存，参数立即生效（无需重启程序）")
        
        # ONNX 模型对输入尺寸敏感，如果模型路径或推理尺寸改变，需要重新加载模型
        if self.MODEL_PATH != old_model_path or self.INFERENCE_SIZE != old_inference_size:
            self._model_loaded = False
            self.log_message("模型路径或推理尺寸已变更，正在重新加载模型...")
            self.start_model_loading()

    # ===================== 核心跟踪与状态判断逻辑 =====================
    def _box_iou_simple(self, box1, box2) -> float:
        x1, y1, x2, y2 = box1
        x1_p, y1_p, x2_p, y2_p = box2
        inter_x1, inter_y1 = max(x1, x1_p), max(y1, y1_p)
        inter_x2, inter_y2 = min(x2, x2_p), min(y2, y2_p)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1: return 0.0
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        area1, area2 = (x2 - x1) * (y2 - y1), (x2_p - x1_p) * (y2_p - y1_p)
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def _is_point_in_roi(self, x, y) -> bool:
        if self.roi is None: return True
        try:
            pt = (int(round(x)), int(round(y)))
            return cv2.pointPolygonTest(self.roi, pt, measureDist=False) >= 0
        except Exception:
            return True

    def _match_tracks(self, current_boxes, prev_tracks, current_frame_idx, video_fps, skip_frames):
        MAX_FRAME_GAP = int(self.MOVEMENT_STABLE_SECONDS * video_fps) + 10
        expired_tids = [tid for tid, data in prev_tracks.items() if current_frame_idx - data.get('last_frame', 0) > MAX_FRAME_GAP]
        for tid in expired_tids: del prev_tracks[tid]
        assigned_tids = set()
        iou_matches = {}
        for i, box in enumerate(current_boxes):
            best_iou, best_tid = 0, None
            for tid, data in prev_tracks.items():
                if tid in assigned_tids: continue
                iou = self._box_iou_simple(box, data['box'])
                if iou > best_iou: best_iou, best_tid = iou, tid
            if best_iou >= self.TRACK_IOU_THRESHOLD and best_tid is not None:
                iou_matches[i] = (best_tid, best_iou)
                assigned_tids.add(best_tid)
        for i, box in enumerate(current_boxes):
            if i in iou_matches: continue
            cx_curr, cy_curr = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            best_dist, best_tid = float('inf'), None
            w, h = box[2] - box[0], box[3] - box[1]
            diag = (w**2 + h**2)**0.5
            max_allowed_dist = max(diag * skip_frames * self.TRACK_DIST_RATIO, 50.0)
            for tid, data in prev_tracks.items():
                if tid in assigned_tids: continue
                hist_box = data['box']
                cx_hist, cy_hist = (hist_box[0] + hist_box[2]) / 2, (hist_box[1] + hist_box[3]) / 2
                dist = ((cx_curr - cx_hist)**2 + (cy_curr - cy_hist)**2)**0.5
                if dist < max_allowed_dist and dist < best_dist:
                    best_dist, best_tid = dist, tid
            if best_tid is not None:
                iou_matches[i] = (best_tid, 0.0)
                assigned_tids.add(best_tid)
        results = []
        for i, box in enumerate(current_boxes):
            if i in iou_matches:
                tid, _ = iou_matches[i]
                results.append((box, tid, False))
            else:
                new_tid = f"track_f{current_frame_idx}_{len(results)}"
                results.append((box, new_tid, True))
        return results

    def _is_target_moving_enhanced(self, track_id, current_box, current_frame_idx, prev_tracks) -> bool:
        prev_data = prev_tracks.get(track_id)
        if prev_data is None: return True
        last_cx, last_cy = prev_data.get('last_cx'), prev_data.get('last_cy')
        last_frame = prev_data.get('last_frame', current_frame_idx)
        if last_cx is None or last_cy is None: return True
        frame_diff = current_frame_idx - last_frame
        if frame_diff <= 0: return False
        cx2, cy2 = (current_box[0] + current_box[2]) / 2, (current_box[1] + current_box[3]) / 2
        dx, dy = abs(cx2 - last_cx), abs(cy2 - last_cy)
        w, h = (current_box[2] - current_box[0]) + 1e-6, (current_box[3] - current_box[1]) + 1e-6
        rel_dx, rel_dy = dx / w, dy / h
        return rel_dx > self.MOVEMENT_RELATIVE_THRESHOLD or rel_dy > self.MOVEMENT_RELATIVE_THRESHOLD

    # ===================== 处理流程控制 =====================
    def start_processing(self):
        if not self.file_paths:
            self.log_message("错误：未选择视频文件"); return
        if not self.save_folder:
            self.log_message("错误：未选择保存路径"); return
        try:
            test = os.path.join(self.save_folder, "test.tmp")
            open(test, 'w').close(); os.remove(test)
            os.makedirs(self.save_folder, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "路径错误", f"保存路径不可写：{e}"); return
        selected = [self.class_names[i] for i, cb in enumerate(self.class_checkboxes) if cb.isChecked()]
        if not selected:
            self.log_message("错误：未选择任何目标类"); return
        try: skip_frames = max(1, min(64, int(self.speed_entry.text())))
        except ValueError: skip_frames = 1
        try: conf = max(0.0, min(1.0, float(self.confidence_entry.text())))
        except ValueError: conf = 0.1
        only_moving = self.only_moving_var.isChecked()
        annotate = self.annotate_var.isChecked()
        self.paused = False; self.pause_event.clear(); self.stopped = False
        self._processing_finished_normally = False
        with self._paths_lock: self._generated_screenshot_paths.clear()
        self.buttons_signal.emit(False, True, True)
        self.log_message("开始处理...")
        self.process_thread = threading.Thread(target=self.process_videos, args=(self.file_paths, self.save_folder, selected, skip_frames, only_moving, annotate, conf), daemon=True)
        self.process_thread.start()

    def pause_processing(self):
        self.paused = not self.paused
        if self.paused:
            self.pause_event.set()
            self.pause_button.setText("继续处理"); self.log_message("处理已暂停"); self.update_status("处理已暂停...")
        else:
            self.pause_event.clear()
            self.pause_button.setText("暂停处理"); self.log_message("处理已继续"); self.update_status("处理中...")

    def stop_processing(self):
        if not self.stopped:
            self.stopped = True; self.paused = False; self.pause_event.set()
            self.log_message("正在停止处理..."); self.update_status("正在停止...")
            while not self.save_queue.empty():
                try: self.save_queue.get_nowait(); self.save_queue.task_done()
                except: break
            if self.process_thread and self.process_thread.is_alive():
                self.log_message("等待推理线程结束...")
                self.process_thread.join(timeout=5.0)
            self.buttons_signal.emit(True, False, False)

    def process_videos(self, file_paths, save_folder, selected_classes, skip_frames, only_moving, annotate_objects, confidence_threshold):
        try:
            total_files = len(file_paths)
            self._total_files = total_files
            for file_idx, file_path in enumerate(file_paths):
                if self.stopped: break
                with self._progress_lock: self._processing_file_index = file_idx
                self.current_frame = 0
                video_info = {'total_frames': 0, 'orig_w': 0, 'orig_h': 0}
                video_fps = 25.0
                if PYAV_AVAILABLE:
                    try:
                        c = av.open(file_path); st = c.streams.video[0]
                        video_info['orig_w'] = int(st.codec_context.width or 0)
                        video_info['orig_h'] = int(st.codec_context.height or 0)
                        video_info['total_frames'] = int(st.frames or 0)
                        try:
                            if st.average_rate: video_fps = float(st.average_rate)
                            elif st.guessed_rate: video_fps = float(st.guessed_rate)
                        except Exception: pass
                        if video_info['total_frames'] <= 0 and c.duration:
                            fps = float(st.average_rate or st.guessed_rate or 25.0)
                            video_info['total_frames'] = int((c.duration / 1000000) * fps)
                        c.close()
                    except Exception as e:
                        self.log_message(f"[Info] PyAV 获取信息失败: {e}")
                if video_info['orig_w'] == 0 or video_info['orig_h'] == 0:
                    cap_probe = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG)
                    if cap_probe.isOpened():
                        video_info['orig_w'] = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
                        video_info['orig_h'] = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        if video_info['total_frames'] <= 0: video_info['total_frames'] = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps_cv = cap_probe.get(cv2.CAP_PROP_FPS)
                        if fps_cv > 0: video_fps = float(fps_cv)
                    cap_probe.release()
                if video_info['orig_w'] == 0 or video_info['orig_h'] == 0:
                    first_frame, _ = read_first_frame(file_path)
                    if first_frame is not None:
                        video_info['orig_h'], video_info['orig_w'] = first_frame.shape[:2]
                    else:
                        self.log_message(f"[Error] 完全无法获取视频信息，跳过: {file_path}")
                        continue
                self.total_frames = video_info['total_frames']
                self._progress_total = video_info['total_frames'] if video_info['total_frames'] > 0 else 1
                prev_tracks = {}
                frame_queue = queue.Queue(maxsize=10)
                def read_frames():
                    frame_idx = 0; preheat_done = False; used_backend = None
                    try:
                        if PYAV_AVAILABLE:
                            try:
                                self.log_message(f"[ReadThread] 启动 PyAV 解码: {os.path.basename(file_path)}")
                                container = av.open(file_path); stream = container.streams.video[0]
                                stream.thread_type = get_thread_type(stream)
                                is_hevc = False
                                try:
                                    codec_name = stream.codec_context.codec.name.lower()
                                    if 'hevc' in codec_name or 'h265' in codec_name: is_hevc = True
                                except: pass
                                preheat_target = 15 if is_hevc else 0
                                for f in pyav_frames(container, stream):
                                    if self.stopped: break
                                    while self.pause_event.is_set() and not self.stopped: self.pause_event.wait(0.1)
                                    if self.stopped: break
                                    frame_idx += 1
                                    arr = safe_to_bgr(f)
                                    if arr is None: continue
                                    if not preheat_done:
                                        if frame_idx <= preheat_target: continue
                                        preheat_done = True
                                    if (frame_idx - 1) % skip_frames == 0:
                                        self.current_frame = frame_idx
                                        try: frame_queue.put((arr.copy(), frame_idx), timeout=0.5)
                                        except queue.Full: pass
                                container.close(); used_backend = "PyAV"
                            except Exception as pyav_err:
                                self.log_message(f"[ReadThread] PyAV 异常: {pyav_err}")
                                try: container.close()
                                except: pass
                                frame_idx = 0; preheat_done = False
                        if used_backend is None:
                            self.log_message(f"[ReadThread] 启动 OpenCV 解码")
                            cap = cv2.VideoCapture(file_path, cv2.CAP_FFMPEG)
                            if not cap.isOpened(): return
                            while cap.isOpened() and not self.stopped:
                                while self.pause_event.is_set() and not self.stopped: self.pause_event.wait(0.1)
                                if self.stopped: break
                                ret = cap.grab()
                                if not ret: continue
                                ret, frame = cap.retrieve()
                                if not ret or frame is None: continue
                                frame_idx += 1
                                if (frame_idx - 1) % skip_frames == 0:
                                    self.current_frame = frame_idx
                                    try: frame_queue.put((frame.copy(), frame_idx), timeout=0.5)
                                    except queue.Full: pass
                            cap.release(); used_backend = "OpenCV"
                    except Exception as global_err:
                        self.log_message(f"[ReadThread] 全局错误: {global_err}")
                    finally:
                        try: frame_queue.put(None, timeout=2)
                        except queue.Full: pass
                reader_thread = threading.Thread(target=read_frames, daemon=True)
                reader_thread.start()
                batch_frames = []
                batch_frame_counts = []
                while True:
                    if self.stopped: break
                    while self.pause_event.is_set() and not self.stopped: self.pause_event.wait(0.1)
                    if self.stopped: break
                    try:
                        item = frame_queue.get(timeout=2)
                        if item is None: break
                    except queue.Empty:
                        if not reader_thread.is_alive(): break
                        continue
                    orig_frame, frame_count = item
                    batch_frames.append(orig_frame)
                    batch_frame_counts.append(frame_count)
                    with self._progress_lock: self._progress_current = frame_count
                    if len(batch_frames) >= self.BATCH_SIZE:
                        self._run_batch_inference_onnx(
                            batch_frames, batch_frame_counts, selected_classes,
                            only_moving, annotate_objects, confidence_threshold,
                            save_folder, file_path, prev_tracks, video_fps, skip_frames
                        )
                        batch_frames.clear()
                        batch_frame_counts.clear()
                if batch_frames:
                    self._run_batch_inference_onnx(
                        batch_frames, batch_frame_counts, selected_classes,
                        only_moving, annotate_objects, confidence_threshold,
                        save_folder, file_path, prev_tracks, video_fps, skip_frames
                    )
                reader_thread.join(timeout=2)
        except Exception as e:
            self.log_message(f"处理出错：{e}\n{traceback.format_exc()}")
            self.update_status(f"错误：{str(e)}")
        finally:
            self.buttons_signal.emit(True, False, False)
            task_file = self._generate_task_summary_file()
            if self.stopped:
                self.update_status("处理已停止"); self.log_message("处理已停止")
            else:
                self._processing_finished_normally = True
                self.update_status("所有文件处理完成！")
            if task_file: self.processing_finished_signal.emit(task_file)
            else: self.processing_finished_signal.emit("")

    def _run_batch_inference_onnx(self, batch_frames, batch_frame_counts, selected_classes,
                                  only_moving, annotate_objects, confidence_threshold,
                                  save_folder, file_path, prev_tracks, video_fps, skip_frames):
        input_size = self.INFERENCE_SIZE
        frames_to_preprocess = []
        for frame in batch_frames:
            if self.crop_rect:
                x1, y1, x2, y2 = self.crop_rect
                h, w = frame.shape[:2]
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w, x2), min(h, y2)
                if cx2 > cx1 and cy2 > cy1:
                    frame = frame[cy1:cy2, cx1:cx2]
            frames_to_preprocess.append(frame)
        batch_4d, scales, dws, dhs = preprocess_batch(frames_to_preprocess, input_size)
        start_time = time.time()
        output = None
        try:
            output = self.onnx_session.run(None, {self.onnx_input_name: batch_4d})
        except Exception as infer_err:
            self.log_message(f"[Error] ONNX 批量推理异常: {infer_err}")
            return
        if output is None: return
        inference_time = time.time() - start_time
        with self._stats_lock:
            self._stats['fps'] = len(batch_frames) / (inference_time + 1e-6)
            self.fps_signal.emit(self._stats['fps'])
        img_shapes = [f.shape[:2] for f in frames_to_preprocess]
        batch_detections = postprocess_yolo26_batch(
            output[0], img_shapes, input_size, scales, dws, dhs,
            conf_thres=confidence_threshold, iou_thres=self.NMS_IOU_THRESHOLD
        )
        for i, (orig_frame, frame_count) in enumerate(zip(batch_frames, batch_frame_counts)):
            detections = batch_detections[i]
            if self.crop_rect and detections:
                cx1, cy1, _, _ = self.crop_rect
                for det in detections:
                    det['x1'] += cx1
                    det['y1'] += cy1
                    det['x2'] += cx1
                    det['y2'] += cy1
            filtered_dets = []
            for det in detections:
                class_name = det['class_name']
                if class_name not in selected_classes: continue
                cx, cy = (det['x1'] + det['x2']) / 2, (det['y1'] + det['y2']) / 2
                if self.roi is not None:
                    if not self._is_point_in_roi(cx, cy): continue
                filtered_dets.append(det)
            preview_annotate_info = []
            targets_to_save = []
            if not filtered_dets:
                if self._preview_active:
                    try:
                        if self._preview_queue.full(): self._preview_queue.get_nowait()
                        self._preview_queue.put_nowait((orig_frame.copy(), frame_count, []))
                    except queue.Full: pass
                continue
            current_boxes = [(det['x1'], det['y1'], det['x2'], det['y2']) for det in filtered_dets]
            matched_results = self._match_tracks(current_boxes, prev_tracks, frame_count, video_fps, skip_frames)
            for idx, (box, track_id, is_new) in enumerate(matched_results):
                det = filtered_dets[idx]
                x1, y1, x2, y2 = box
                class_name = det['class_name']
                class_display = det['class_cn']
                score = det['score']
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                if track_id not in prev_tracks:
                    prev_tracks[track_id] = {
                        'last_cx': cx, 'last_cy': cy, 'last_frame': frame_count,
                        'last_moved_frame': frame_count, 'box': [x1, y1, x2, y2],
                        'logged_entry': False, 'logged_still2move': False
                    }
                track_state = prev_tracks[track_id]
                last_seen_frame = track_state.get('last_frame', frame_count)
                is_new_target = (track_state.get('last_frame') == frame_count and
                                track_state.get('logged_entry') is False and
                                track_state.get('logged_still2move') is False)
                is_reappeared = is_new_target or ((frame_count - last_seen_frame) > (skip_frames + 1))
                is_in_roi = self._is_point_in_roi(cx, cy)
                is_moving = self._is_target_moving_enhanced(track_id, [x1, y1, x2, y2], frame_count, prev_tracks)
                is_active_trigger = is_moving or not only_moving or is_new_target
                should_save = False
                if is_reappeared:
                    if is_active_trigger: should_save = True
                    track_state['logged_still2move'] = False
                    track_state['last_moved_frame'] = frame_count
                    track_state['logged_entry'] = True if (is_in_roi and is_active_trigger) else False
                elif not is_in_roi:
                    track_state['logged_entry'] = False
                    track_state['logged_still2move'] = False
                else:
                    if is_active_trigger and not track_state.get('logged_entry', False):
                        should_save = True
                        track_state['logged_entry'] = True
                    elif is_moving and track_state.get('logged_entry', False):
                        stable_frames = frame_count - track_state.get('last_moved_frame', frame_count)
                        stable_seconds = stable_frames / max(1.0, video_fps)
                        if stable_seconds >= self.MOVEMENT_STABLE_SECONDS and not track_state.get('logged_still2move', False):
                            should_save = True
                            track_state['logged_still2move'] = True
                track_state['last_cx'], track_state['last_cy'] = cx, cy
                track_state['last_frame'] = frame_count
                track_state['box'] = [x1, y1, x2, y2]
                if is_moving: track_state['last_moved_frame'] = frame_count
                preview_annotate_info.append((x1, y1, x2, y2, class_display, float(score), should_save))
                if should_save:
                    targets_to_save.append((x1, y1, x2, y2, class_display, score))
            if targets_to_save:
                video_name = Path(file_path).stem
                for x1, y1, x2, y2, class_display, score in targets_to_save:
                    if annotate_objects:
                        annotated_frame = orig_frame.copy()
                        color = COLORS[hash(class_display) % COLORS_COUNT]
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        class_en = self.CHINESE_TO_ENGLISH.get(class_display, class_display)
                        text = f"{class_en} {score:.2f}"
                        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        text_x = x1
                        text_y = y1 - 10 if y1 - 10 > 0 else y1 + text_h + 10
                        cv2.rectangle(annotated_frame, (text_x, text_y - text_h - 2), (text_x + text_w + 2, text_y + 2), color, -1)
                        cv2.putText(annotated_frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        image_to_save = annotated_frame
                    else:
                        image_to_save = orig_frame.copy()
                    safe_class = sanitize_filename(class_display)
                    filename = f"{video_name}_frame{frame_count}_{safe_class}.jpg"
                    save_path = os.path.join(save_folder, filename)
                    try:
                        self.save_queue.put((image_to_save, save_path), timeout=2.0)
                        with self._stats_lock:
                            self._stats['total_targets'] += 1
                            self._stats['targets_by_class'][class_display] = self._stats['targets_by_class'].get(class_display, 0) + 1
                            self.targets_signal.emit(self._stats['total_targets'])
                        with self._paths_lock:
                            self._generated_screenshot_paths.append(os.path.abspath(save_path))
                    except queue.Full:
                        self.log_message(f"[警告] 保存队列已满，丢弃截图: {filename}")
            if self._preview_active:
                try:
                    if self._preview_queue.full(): self._preview_queue.get_nowait()
                    self._preview_queue.put_nowait((orig_frame.copy(), frame_count, preview_annotate_info))
                except queue.Full:
                    pass

    def _update_progress_bar(self):
        with self._progress_lock:
            if self._processing_finished_normally:
                self.progress_signal.emit(100); self.status_signal.emit("所有文件处理完成！"); return
            if self.stopped: status_text = "处理已停止"
            elif self._total_files <= 0: status_text = "准备中..."
            else:
                file_progress = self._progress_current / self._progress_total if self._progress_total > 0 else 0
                overall_progress = (self._processing_file_index + file_progress) / self._total_files
                progress_percent = min(99, int(overall_progress * 100 + 0.5))
                self.progress_signal.emit(progress_percent)
                status_text = f"处理文件 {self._processing_file_index + 1}/{self._total_files} | 帧：{self._progress_current}/{self._progress_total}"
            if not self._processing_finished_normally: self.status_signal.emit(status_text)

    def update_stats_periodically(self):
        with self._stats_lock:
            fps = self._stats['fps']; total_targets = self._stats['total_targets']
        self.fps_signal.emit(fps); self.targets_signal.emit(total_targets)

    def _generate_task_summary_file(self) -> str:
        with self._paths_lock: paths = list(self._generated_screenshot_paths)
        if not paths:
            self.log_message("无截图生成，跳过任务记录文件创建。"); return ""
        unique_paths = list(dict.fromkeys(paths))
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        task_filename = f"任务_{timestamp}.txt"
        task_filepath = os.path.join(self.save_folder, task_filename)
        try:
            with open(task_filepath, "w", encoding="utf-8") as f:
                f.write("[Processed Videos]\n")
                for video_path in self.file_paths: f.write(f"{os.path.abspath(video_path)}\n")
                f.write("\n[Generated Screenshots]\n")
                for img_path in unique_paths: f.write(f"{img_path}\n")
            self.log_message(f"任务记录文件已生成（已去重）: {task_filepath}")
            return os.path.abspath(task_filepath)
        except Exception as e:
            self.log_message(f"生成任务记录文件失败：{e}")
            QMessageBox.warning(self, "警告", f"无法创建任务记录文件：\n{e}")
            return ""

    def closeEvent(self, event):
        self.stopped = True
        self.pause_event.set()
        if getattr(self, 'process_thread', None) and self.process_thread.is_alive():
            self.log_message("正在关闭推理线程...")
            self.process_thread.join(timeout=5.0)
        try:
            self.save_queue.put(None)
            if self.save_thread.is_alive():
                self.save_thread.join(timeout=2.0)
        except: pass
        event.accept()

    def on_processing_finished(self, task_file_path: str):
        if hasattr(self, '_view_results_button') and self._view_results_button:
            self._view_results_button.deleteLater(); self._view_results_button = None
        if not task_file_path: return
        self._view_results_button = QPushButton("查看结果")
        self._view_results_button.clicked.connect(lambda: self.launch_result_viewer(task_file_path))
        if hasattr(self, 'right_layout') and self.right_layout:
            self.right_layout.insertWidget(2, self._view_results_button)
        else: self.log_message("警告：无法定位右侧布局")

def main():
    app = QApplication(sys.argv)
    splash_pix = QPixmap(400, 200)
    splash_pix.fill(Qt.white)
    painter = QPainter(splash_pix)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor(66, 133, 244), 3))
    painter.drawRect(10, 10, 380, 180)
    painter.setPen(QColor(33, 33, 33))
    painter.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
    painter.drawText(QRect(0, 40, 400, 40), Qt.AlignCenter, "视频目标检测截图工具")
    painter.setFont(QFont("Microsoft YaHei", 10))
    painter.drawText(QRect(0, 90, 400, 30), Qt.AlignCenter, "V3.1 by geckotao")
    painter.setPen(QColor(220, 50, 47))
    painter.drawText(QRect(0, 130, 400, 30), Qt.AlignCenter, "⏳ 程序初始化中...")
    painter.end()
    splash = QSplashScreen(splash_pix)
    splash.show()
    app.processEvents()
    window = MainWindow()
    window.showMaximized()
    splash.finish(window)
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
