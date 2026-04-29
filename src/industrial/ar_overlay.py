import time
import threading
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
import numpy as np
import cv2

try:
    import cv2.aruco as aruco
    ARUCO_AVAILABLE = True
except ImportError:
    ARUCO_AVAILABLE = False
    print("警告: OpenCV ArUco 模块不可用，AR标记检测功能受限")

from .events import (
    ARMarker,
    DisassemblyStep,
    EquipmentInfo,
    IndustrialEventType
)
from ..events import get_event_bus


@dataclass
class CameraCalibration:
    camera_matrix: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros((1, 5), dtype=np.float64))
    image_width: int = 640
    image_height: int = 480
    is_calibrated: bool = False


@dataclass
class ARModel:
    model_id: str = ""
    name: str = ""
    equipment_id: str = ""
    
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    faces: List[List[int]] = field(default_factory=list)
    
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    
    color: Tuple[int, int, int] = (100, 200, 255)
    edge_color: Tuple[int, int, int] = (50, 100, 200)
    alpha: float = 0.7
    
    visibility: float = 1.0
    is_highlighted: bool = False
    highlight_color: Tuple[int, int, int] = (255, 255, 0)


@dataclass
class PipelineOverlay:
    pipeline_id: str = ""
    name: str = ""
    equipment_id: str = ""
    
    start_point: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    end_point: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    waypoints: List[Tuple[float, float, float]] = field(default_factory=list)
    
    direction: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    flow_velocity: float = 1.0
    
    color: Tuple[int, int, int] = (0, 255, 0)
    width: float = 0.01
    is_animated: bool = True
    
    content_type: str = "fluid"
    description: str = ""


class ARMarkerDetector:
    ARUCO_DICTS = {
        '4x4_50': aruco.DICT_4X4_50 if ARUCO_AVAILABLE else 0,
        '4x4_100': aruco.DICT_4X4_100 if ARUCO_AVAILABLE else 1,
        '4x4_250': aruco.DICT_4X4_250 if ARUCO_AVAILABLE else 2,
        '4x4_1000': aruco.DICT_4X4_1000 if ARUCO_AVAILABLE else 3,
        '5x5_50': aruco.DICT_5X5_50 if ARUCO_AVAILABLE else 4,
        '6x6_50': aruco.DICT_6X6_50 if ARUCO_AVAILABLE else 5,
        '7x7_50': aruco.DICT_7X7_50 if ARUCO_AVAILABLE else 6,
    }

    def __init__(
        self,
        marker_size: float = 0.1,
        dictionary_name: str = '6x6_50',
        camera_calibration: Optional[CameraCalibration] = None
    ):
        self.marker_size = marker_size
        self.dictionary_name = dictionary_name
        self.camera_calibration = camera_calibration if camera_calibration else CameraCalibration()
        
        self._aruco_dict: Optional[Any] = None
        self._detector_parameters: Optional[Any] = None
        
        self._detected_markers: Dict[int, ARMarker] = {}
        self._marker_history: deque = deque(maxlen=10)
        
        self._smoothing_window: int = 3
        self._position_history: Dict[int, deque] = {}
        self._rotation_history: Dict[int, deque] = {}
        
        self._initialize_detector()
        
    def _initialize_detector(self):
        if not ARUCO_AVAILABLE:
            return
            
        try:
            dict_id = self.ARUCO_DICTS.get(self.dictionary_name, aruco.DICT_6X6_50)
            self._aruco_dict = aruco.getPredefinedDictionary(dict_id)
            self._detector_parameters = aruco.DetectorParameters()
            
            if hasattr(self._detector_parameters, 'adaptiveThreshWinSizeMin'):
                self._detector_parameters.adaptiveThreshWinSizeMin = 3
                self._detector_parameters.adaptiveThreshWinSizeMax = 23
                self._detector_parameters.adaptiveThreshWinSizeStep = 10
                self._detector_parameters.minMarkerPerimeterRate = 0.03
                self._detector_parameters.polygonalApproxAccuracyRate = 0.05
                self._detector_parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
                
        except Exception as e:
            print(f"AR标记检测器初始化失败: {e}")
            
    def detect(
        self,
        frame: np.ndarray
    ) -> Tuple[List[int], List[np.ndarray], Optional[np.ndarray]]:
        if not ARUCO_AVAILABLE or self._aruco_dict is None:
            return [], [], None
            
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, rejected = aruco.detectMarkers(
                gray,
                self._aruco_dict,
                parameters=self._detector_parameters
            )
            
            if ids is not None and len(ids) > 0:
                ids = [int(id[0]) for id in ids]
                return ids, corners, rejected
            else:
                return [], [], None
                
        except Exception as e:
            print(f"AR标记检测错误: {e}")
            return [], [], None
            
    def estimate_pose(
        self,
        corners: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not ARUCO_AVAILABLE:
            return None, None
            
        try:
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                [corners],
                self.marker_size,
                self.camera_calibration.camera_matrix,
                self.camera_calibration.dist_coeffs
            )
            
            if rvecs is not None and len(rvecs) > 0:
                return rvecs[0][0], tvecs[0][0]
                
            return None, None
            
        except Exception as e:
            print(f"姿态估计错误: {e}")
            return None, None
            
    def detect_and_estimate(
        self,
        frame: np.ndarray
    ) -> Dict[int, ARMarker]:
        detected = {}
        
        ids, corners_list, _ = self.detect(frame)
        
        for i, marker_id in enumerate(ids):
            corners = corners_list[i]
            
            rvec, tvec = self.estimate_pose(corners)
            
            position = (0.0, 0.0, 0.0)
            rotation = (0.0, 0.0, 0.0)
            confidence = 0.8
            
            if tvec is not None:
                position = (float(tvec[0]), float(tvec[1]), float(tvec[2]))
            if rvec is not None:
                rotation = (float(rvec[0]), float(rvec[1]), float(rvec[2]))
                
            if marker_id not in self._position_history:
                self._position_history[marker_id] = deque(maxlen=self._smoothing_window)
                self._rotation_history[marker_id] = deque(maxlen=self._smoothing_window)
                
            self._position_history[marker_id].append(position)
            self._rotation_history[marker_id].append(rotation)
            
            smoothed_position = self._smooth_position(marker_id)
            smoothed_rotation = self._smooth_rotation(marker_id)
            
            marker = ARMarker(
                marker_id=marker_id,
                equipment_id=f"EQ_{marker_id}",
                position=smoothed_position,
                rotation=smoothed_rotation,
                confidence=confidence
            )
            
            detected[marker_id] = marker
            self._detected_markers[marker_id] = marker
            
        for marker_id in list(self._detected_markers.keys()):
            if marker_id not in ids:
                del self._detected_markers[marker_id]
                
        return detected
        
    def _smooth_position(self, marker_id: int) -> Tuple[float, float, float]:
        history = self._position_history.get(marker_id, [])
        if not history:
            return (0.0, 0.0, 0.0)
            
        x = sum(p[0] for p in history) / len(history)
        y = sum(p[1] for p in history) / len(history)
        z = sum(p[2] for p in history) / len(history)
        
        return (x, y, z)
        
    def _smooth_rotation(self, marker_id: int) -> Tuple[float, float, float]:
        history = self._rotation_history.get(marker_id, [])
        if not history:
            return (0.0, 0.0, 0.0)
            
        x = sum(r[0] for r in history) / len(history)
        y = sum(r[1] for r in history) / len(history)
        z = sum(r[2] for r in history) / len(history)
        
        return (x, y, z)
        
    def draw_markers(
        self,
        frame: np.ndarray,
        markers: Dict[int, ARMarker]
    ) -> np.ndarray:
        if not ARUCO_AVAILABLE:
            return frame
            
        display = frame.copy()
        
        ids = list(markers.keys())
        corners_list = []
        
        for marker_id in markers:
            pass
            
        if ids:
            h, w = frame.shape[:2]
            for marker_id, marker in markers.items():
                cx = int(marker.position[0] * w / 2 + w / 2)
                cy = int(marker.position[1] * h / 2 + h / 2)
                
                cv2.circle(display, (cx, cy), 20, (0, 255, 0), 2)
                cv2.putText(
                    display,
                    f"ID: {marker_id}",
                    (cx - 30, cy - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
                
        return display


class ARModelManager:
    STANDARD_MODELS: Dict[str, Dict[str, Any]] = {
        'pump': {
            'name': '离心泵',
            'description': '标准工业离心泵',
            'vertices': [
                (-0.5, -0.3, -0.2), (0.5, -0.3, -0.2), (0.5, 0.3, -0.2), (-0.5, 0.3, -0.2),
                (-0.4, -0.2, 0.2), (0.4, -0.2, 0.2), (0.4, 0.2, 0.2), (-0.4, 0.2, 0.2),
                (-0.3, -0.1, 0.3), (0.3, -0.1, 0.3), (0.3, 0.1, 0.3), (-0.3, 0.1, 0.3),
            ],
            'edges': [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
                (8, 9), (9, 10), (10, 11), (11, 8),
                (4, 8), (5, 9), (6, 10), (7, 11),
            ],
            'color': (150, 100, 80),
        },
        'motor': {
            'name': '电动机',
            'description': '标准三相异步电动机',
            'vertices': [
                (-0.6, -0.15, -0.15), (0.6, -0.15, -0.15), (0.6, 0.15, -0.15), (-0.6, 0.15, -0.15),
                (-0.6, -0.15, 0.15), (0.6, -0.15, 0.15), (0.6, 0.15, 0.15), (-0.6, 0.15, 0.15),
                (0.6, -0.08, -0.08), (0.8, -0.08, -0.08), (0.8, 0.08, -0.08), (0.6, 0.08, -0.08),
                (0.6, -0.08, 0.08), (0.8, -0.08, 0.08), (0.8, 0.08, 0.08), (0.6, 0.08, 0.08),
            ],
            'edges': [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
                (8, 9), (9, 10), (10, 11), (11, 8),
                (12, 13), (13, 14), (14, 15), (15, 12),
                (8, 12), (9, 13), (10, 14), (11, 15),
            ],
            'color': (80, 80, 80),
        },
        'valve': {
            'name': '阀门',
            'description': '标准工业阀门',
            'vertices': [
                (-0.4, -0.12, -0.12), (0.4, -0.12, -0.12), (0.4, 0.12, -0.12), (-0.4, 0.12, -0.12),
                (-0.4, -0.12, 0.12), (0.4, -0.12, 0.12), (0.4, 0.12, 0.12), (-0.4, 0.12, 0.12),
                (-0.08, -0.08, -0.15), (0.08, -0.08, -0.15), (0.08, 0.08, -0.15), (-0.08, 0.08, -0.15),
                (-0.08, -0.08, -0.3), (0.08, -0.08, -0.3), (0.08, 0.08, -0.3), (-0.08, 0.08, -0.3),
            ],
            'edges': [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
                (8, 9), (9, 10), (10, 11), (11, 8),
                (12, 13), (13, 14), (14, 15), (15, 12),
                (8, 12), (9, 13), (10, 14), (11, 15),
            ],
            'color': (100, 150, 200),
        },
        'pipe': {
            'name': '管道',
            'description': '标准工业管道',
            'vertices': [
                (-0.8, -0.1, -0.1), (0.8, -0.1, -0.1), (0.8, 0.1, -0.1), (-0.8, 0.1, -0.1),
                (-0.8, -0.1, 0.1), (0.8, -0.1, 0.1), (0.8, 0.1, 0.1), (-0.8, 0.1, 0.1),
            ],
            'edges': [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ],
            'color': (180, 180, 180),
        },
        'tank': {
            'name': '储罐',
            'description': '标准工业储罐',
            'vertices': [
                (-0.4, -0.5, -0.4), (0.4, -0.5, -0.4), (0.4, 0.5, -0.4), (-0.4, 0.5, -0.4),
                (-0.4, -0.5, 0.4), (0.4, -0.5, 0.4), (0.4, 0.5, 0.4), (-0.4, 0.5, 0.4),
            ],
            'edges': [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ],
            'color': (120, 120, 180),
        },
    }

    def __init__(self):
        self._models: Dict[str, ARModel] = {}
        self._equipment_bindings: Dict[str, List[str]] = {}
        
    def create_standard_model(
        self,
        model_type: str,
        model_id: str,
        equipment_id: str = "",
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> Optional[ARModel]:
        if model_type not in self.STANDARD_MODELS:
            print(f"未知模型类型: {model_type}")
            return None
            
        model_def = self.STANDARD_MODELS[model_type]
        
        model = ARModel(
            model_id=model_id,
            name=model_def['name'],
            equipment_id=equipment_id,
            vertices=model_def['vertices'],
            edges=model_def['edges'],
            position=position,
            rotation=rotation,
            scale=scale,
            color=model_def['color']
        )
        
        self._models[model_id] = model
        
        if equipment_id:
            if equipment_id not in self._equipment_bindings:
                self._equipment_bindings[equipment_id] = []
            self._equipment_bindings[equipment_id].append(model_id)
            
        return model
        
    def add_model(self, model: ARModel):
        self._models[model.model_id] = model
        
        if model.equipment_id:
            if model.equipment_id not in self._equipment_bindings:
                self._equipment_bindings[model.equipment_id] = []
            self._equipment_bindings[model.equipment_id].append(model.model_id)
            
    def get_model(self, model_id: str) -> Optional[ARModel]:
        return self._models.get(model_id)
        
    def get_equipment_models(self, equipment_id: str) -> List[ARModel]:
        model_ids = self._equipment_bindings.get(equipment_id, [])
        return [self._models[mid] for mid in model_ids if mid in self._models]
        
    def get_all_models(self) -> List[ARModel]:
        return list(self._models.values())
        
    def update_model_pose(
        self,
        model_id: str,
        position: Optional[Tuple[float, float, float]] = None,
        rotation: Optional[Tuple[float, float, float]] = None,
        scale: Optional[Tuple[float, float, float]] = None
    ) -> bool:
        model = self._models.get(model_id)
        if not model:
            return False
            
        if position is not None:
            model.position = position
        if rotation is not None:
            model.rotation = rotation
        if scale is not None:
            model.scale = scale
            
        return True
        
    def set_model_highlight(self, model_id: str, highlighted: bool = True):
        model = self._models.get(model_id)
        if model:
            model.is_highlighted = highlighted
            
    def remove_model(self, model_id: str):
        if model_id in self._models:
            model = self._models[model_id]
            if model.equipment_id in self._equipment_bindings:
                if model_id in self._equipment_bindings[model.equipment_id]:
                    self._equipment_bindings[model.equipment_id].remove(model_id)
            del self._models[model_id]
            
    def clear(self):
        self._models.clear()
        self._equipment_bindings.clear()


class DisassemblyGuide:
    def __init__(self):
        self._steps: List[DisassemblyStep] = []
        self._current_step_index: int = -1
        self._is_active: bool = False
        
        self._step_templates: Dict[str, List[Dict[str, Any]]] = {
            'pump': [
                {
                    'description': '断开电机联轴器保护罩',
                    'part_name': '联轴器保护罩',
                    'expected_time': 5.0,
                    'difficulty': 1,
                    'tools': ['扳手'],
                    'warnings': ['注意螺丝位置'],
                    'tips': ['按顺序放置螺丝'],
                    'next_steps': [1]
                },
                {
                    'description': '标记联轴器对准位置',
                    'part_name': '联轴器',
                    'expected_time': 2.0,
                    'difficulty': 1,
                    'tools': ['记号笔'],
                    'warnings': [],
                    'tips': ['确保标记清晰'],
                    'next_steps': [2]
                },
                {
                    'description': '拆卸泵进出口法兰螺栓',
                    'part_name': '进出口法兰',
                    'expected_time': 10.0,
                    'difficulty': 2,
                    'tools': ['重型扳手', '千斤顶'],
                    'warnings': ['注意管内残余压力', '使用适当的个人防护设备'],
                    'tips': ['对角松开螺栓', '准备接油盘'],
                    'next_steps': [3]
                },
                {
                    'description': '拆卸泵体地脚螺栓',
                    'part_name': '地脚螺栓',
                    'expected_time': 8.0,
                    'difficulty': 2,
                    'tools': ['重型扳手', '铜棒'],
                    'warnings': ['防止泵体倾倒'],
                    'tips': ['先松动所有螺栓再拆卸'],
                    'next_steps': [4]
                },
                {
                    'description': '将泵体移出维修位置',
                    'part_name': '泵体',
                    'expected_time': 15.0,
                    'difficulty': 3,
                    'tools': ['行车', '吊带', '撬棍'],
                    'warnings': ['确认吊装点牢固', '保持平衡'],
                    'tips': ['使用专用吊装工具', '平稳移动'],
                    'next_steps': []
                }
            ],
            'motor': [
                {
                    'description': '断开电源接线',
                    'part_name': '电机接线盒',
                    'expected_time': 8.0,
                    'difficulty': 2,
                    'tools': ['螺丝刀', '万用表'],
                    'warnings': ['必须先断电', '确认电源已断开'],
                    'tips': ['标记接线位置', '测量电压确认断电'],
                    'next_steps': [1]
                },
                {
                    'description': '拆卸联轴器',
                    'part_name': '联轴器',
                    'expected_time': 10.0,
                    'difficulty': 2,
                    'tools': ['拉马', '铜棒'],
                    'warnings': ['不要硬敲', '注意轴承保护'],
                    'tips': ['使用加热法辅助拆卸'],
                    'next_steps': [2]
                },
                {
                    'description': '拆卸电机端盖',
                    'part_name': '端盖',
                    'expected_time': 15.0,
                    'difficulty': 3,
                    'tools': ['扳手', '铜棒', '螺丝刀'],
                    'warnings': ['不要损坏绕组', '注意轴承位置'],
                    'tips': ['标记端盖位置', '记录垫片数量'],
                    'next_steps': []
                }
            ],
            'valve': [
                {
                    'description': '关闭阀门并确认隔离',
                    'part_name': '阀门',
                    'expected_time': 3.0,
                    'difficulty': 1,
                    'tools': ['扳手'],
                    'warnings': ['确认上下游阀门已关闭', '确认管道已泄压'],
                    'tips': ['挂牌上锁'],
                    'next_steps': [1]
                },
                {
                    'description': '拆卸法兰螺栓',
                    'part_name': '法兰',
                    'expected_time': 10.0,
                    'difficulty': 2,
                    'tools': ['重型扳手'],
                    'warnings': ['注意管内残余介质', '对角松开'],
                    'tips': ['准备接料容器'],
                    'next_steps': [2]
                },
                {
                    'description': '将阀门移出',
                    'part_name': '阀门',
                    'expected_time': 8.0,
                    'difficulty': 2,
                    'tools': ['吊装工具'],
                    'warnings': ['注意重量'],
                    'tips': ['使用专用夹具'],
                    'next_steps': []
                }
            ]
        }
        
    def create_guide(
        self,
        equipment_type: str,
        equipment_id: str = ""
    ) -> bool:
        if equipment_type not in self._step_templates:
            print(f"未知设备类型: {equipment_type}")
            return False
            
        templates = self._step_templates[equipment_type]
        self._steps = []
        
        for i, template in enumerate(templates):
            step = DisassemblyStep(
                step_id=i,
                description=template['description'],
                equipment_id=equipment_id,
                part_name=template['part_name'],
                expected_time=template['expected_time'],
                difficulty=template['difficulty'],
                tools=template['tools'],
                warnings=template['warnings'],
                tips=template['tips'],
                next_steps=template['next_steps']
            )
            self._steps.append(step)
            
        self._current_step_index = 0
        self._is_active = True
        
        print(f"拆解指南已创建: {equipment_type}, 共 {len(self._steps)} 步")
        return True
        
    def get_current_step(self) -> Optional[DisassemblyStep]:
        if not self._is_active or self._current_step_index < 0:
            return None
        if self._current_step_index >= len(self._steps):
            return None
        return self._steps[self._current_step_index]
        
    def get_step(self, index: int) -> Optional[DisassemblyStep]:
        if 0 <= index < len(self._steps):
            return self._steps[index]
        return None
        
    def get_all_steps(self) -> List[DisassemblyStep]:
        return self._steps.copy()
        
    def next_step(self) -> Optional[DisassemblyStep]:
        if not self._is_active:
            return None
            
        current_step = self.get_current_step()
        if current_step:
            current_step.is_completed = True
            current_step.completed_at = time.time()
            
        self._current_step_index += 1
        
        if self._current_step_index >= len(self._steps):
            print("拆解指南已完成!")
            self._is_active = False
            return None
            
        return self.get_current_step()
        
    def previous_step(self) -> Optional[DisassemblyStep]:
        if self._current_step_index > 0:
            self._current_step_index -= 1
            current_step = self.get_current_step()
            if current_step:
                current_step.is_completed = False
                current_step.completed_at = None
            return current_step
        return None
        
    def go_to_step(self, index: int) -> bool:
        if 0 <= index < len(self._steps):
            self._current_step_index = index
            return True
        return False
        
    def complete_step(self) -> bool:
        current_step = self.get_current_step()
        if current_step:
            current_step.is_completed = True
            current_step.completed_at = time.time()
            return True
        return False
        
    def get_progress(self) -> Dict[str, Any]:
        if not self._steps:
            return {'completed': 0, 'total': 0, 'progress': 0.0}
            
        completed = sum(1 for s in self._steps if s.is_completed)
        total = len(self._steps)
        
        return {
            'completed': completed,
            'total': total,
            'progress': completed / total if total > 0 else 0.0,
            'current_step': self._current_step_index,
            'is_active': self._is_active
        }
        
    def reset(self):
        for step in self._steps:
            step.is_completed = False
            step.completed_at = None
        self._current_step_index = 0
        self._is_active = len(self._steps) > 0
        
    def is_active(self) -> bool:
        return self._is_active


class AROverlaySystem:
    def __init__(
        self,
        camera_width: int = 640,
        camera_height: int = 480,
        marker_size: float = 0.1
    ):
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.marker_size = marker_size
        
        self.camera_calibration = CameraCalibration(
            image_width=camera_width,
            image_height=camera_height
        )
        
        self._set_default_calibration()
        
        self.marker_detector = ARMarkerDetector(
            marker_size=marker_size,
            camera_calibration=self.camera_calibration
        )
        
        self.model_manager = ARModelManager()
        self.disassembly_guide = DisassemblyGuide()
        
        self._detected_markers: Dict[int, ARMarker] = {}
        self._is_running = False
        self._animation_time: float = 0.0
        
        self._pipelines: List[PipelineOverlay] = []
        
        self.event_bus = get_event_bus()
        
    def _set_default_calibration(self):
        fx = 500.0
        fy = 500.0
        cx = self.camera_width / 2
        cy = self.camera_height / 2
        
        self.camera_calibration.camera_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        self.camera_calibration.dist_coeffs = np.zeros((1, 5), dtype=np.float64)
        self.camera_calibration.is_calibrated = True
        
    def add_equipment_model(
        self,
        equipment_type: str,
        equipment_id: str,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> bool:
        model_id = f"model_{equipment_id}"
        
        model = self.model_manager.create_standard_model(
            model_type=equipment_type,
            model_id=model_id,
            equipment_id=equipment_id,
            position=position,
            rotation=rotation
        )
        
        return model is not None
        
    def add_pipeline(
        self,
        pipeline_id: str,
        name: str,
        start_point: Tuple[float, float, float],
        end_point: Tuple[float, float, float],
        color: Tuple[int, int, int] = (0, 255, 0),
        content_type: str = "fluid"
    ):
        pipeline = PipelineOverlay(
            pipeline_id=pipeline_id,
            name=name,
            start_point=start_point,
            end_point=end_point,
            color=color,
            content_type=content_type
        )
        self._pipelines.append(pipeline)
        
    def create_disassembly_guide(self, equipment_type: str, equipment_id: str = "") -> bool:
        return self.disassembly_guide.create_guide(equipment_type, equipment_id)
        
    def process_frame(
        self,
        frame: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        display = frame.copy()
        
        self._detected_markers = self.marker_detector.detect_and_estimate(frame)
        
        self._animation_time += 0.016
        
        display = self._draw_models(display)
        
        display = self._draw_pipelines(display)
        
        display = self._draw_disassembly_guide(display)
        
        info = {
            'markers_detected': len(self._detected_markers),
            'markers': list(self._detected_markers.keys()),
            'models_count': len(self.model_manager.get_all_models()),
            'guide_active': self.disassembly_guide.is_active(),
            'guide_progress': self.disassembly_guide.get_progress()
        }
        
        return display, info
        
    def _draw_models(self, frame: np.ndarray) -> np.ndarray:
        display = frame.copy()
        h, w = frame.shape[:2]
        
        for marker_id, marker in self._detected_markers.items():
            equipment_models = self.model_manager.get_equipment_models(f"EQ_{marker_id}")
            
            if not equipment_models:
                cx = int(marker.position[0] * w / 4 + w / 2)
                cy = int(marker.position[1] * h / 4 + h / 2)
                
                cv2.rectangle(display, (cx-50, cy-30), (cx+50, cy+30), (100, 200, 255), 2)
                cv2.putText(
                    display,
                    f"设备 {marker_id}",
                    (cx-40, cy-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (100, 200, 255),
                    1
                )
                
                cv2.putText(
                    display,
                    f"添加模型查看透视",
                    (cx-50, cy+15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (150, 150, 150),
                    1
                )
                
        models = self.model_manager.get_all_models()
        for model in models:
            center_x = int(model.position[0] * w / 4 + w / 2)
            center_y = int(model.position[1] * h / 4 + h / 2)
            
            scale = int(50 * model.scale[0])
            
            color = model.highlight_color if model.is_highlighted else model.color
            
            if model.name == '离心泵' or model.name == '储罐':
                cv2.ellipse(display, (center_x, center_y), (scale, scale // 2), 0, 0, 360, color, 2)
                cv2.ellipse(display, (center_x, center_y + scale // 2), (scale, scale // 4), 0, 0, 360, color, 2)
            elif model.name == '电动机':
                cv2.rectangle(display, (center_x-scale, center_y-scale//3), (center_x+scale, center_y+scale//3), color, 2)
                cv2.rectangle(display, (center_x+scale, center_y-scale//4), (center_x+scale+scale//3, center_y+scale//4), color, 2)
            elif model.name == '阀门':
                cv2.rectangle(display, (center_x-scale, center_y-scale//4), (center_x+scale, center_y+scale//4), color, 2)
                cv2.circle(display, (center_x, center_y), scale // 2, color, 2)
                cv2.line(display, (center_x, center_y-scale//2), (center_x, center_y+scale//2), color, 2)
            else:
                cv2.rectangle(display, (center_x-scale, center_y-scale//2), (center_x+scale, center_y+scale//2), color, 2)
                
            cv2.putText(
                display,
                model.name,
                (center_x - 30, center_y + scale + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )
            
            if model.is_highlighted:
                cv2.circle(display, (center_x, center_y), scale + 10, model.highlight_color, 3)
                
        return display
        
    def _draw_pipelines(self, frame: np.ndarray) -> np.ndarray:
        display = frame.copy()
        h, w = frame.shape[:2]
        
        for pipeline in self._pipelines:
            start_px = (
                int(pipeline.start_point[0] * w / 4 + w / 2),
                int(pipeline.start_point[1] * h / 4 + h / 2)
            )
            end_px = (
                int(pipeline.end_point[0] * w / 4 + w / 2),
                int(pipeline.end_point[1] * h / 4 + h / 2)
            )
            
            cv2.line(display, start_px, end_px, pipeline.color, 4)
            
            if pipeline.is_animated:
                offset = (self._animation_time * pipeline.flow_velocity) % 1.0
                flow_x = int(start_px[0] + (end_px[0] - start_px[0]) * offset)
                flow_y = int(start_px[1] + (end_px[1] - start_px[1]) * offset)
                
                cv2.circle(display, (flow_x, flow_y), 6, (255, 255, 255), -1)
                
            mid_px = (
                (start_px[0] + end_px[0]) // 2,
                (start_px[1] + end_px[1]) // 2
            )
            
            dir_x = end_px[0] - start_px[0]
            dir_y = end_px[1] - start_px[1]
            length = max(1, int(math.sqrt(dir_x**2 + dir_y**2)))
            if length > 20:
                arrow_size = min(20, length // 4)
                angle = math.atan2(dir_y, dir_x)
                
                arrow_tip = (mid_px[0] + int(dir_x / length * 10), mid_px[1] + int(dir_y / length * 10))
                arrow_back1 = (
                    mid_px[0] + int(-math.cos(angle + 0.5) * arrow_size),
                    mid_px[1] + int(-math.sin(angle + 0.5) * arrow_size)
                )
                arrow_back2 = (
                    mid_px[0] + int(-math.cos(angle - 0.5) * arrow_size),
                    mid_px[1] + int(-math.sin(angle - 0.5) * arrow_size)
                )
                
                points = np.array([arrow_tip, arrow_back1, arrow_back2], np.int32)
                cv2.fillPoly(display, [points], pipeline.color)
                
        return display
        
    def _draw_disassembly_guide(self, frame: np.ndarray) -> np.ndarray:
        display = frame.copy()
        
        if not self.disassembly_guide.is_active():
            return display
            
        current_step = self.disassembly_guide.get_current_step()
        progress = self.disassembly_guide.get_progress()
        
        if current_step:
            h, w = frame.shape[:2]
            
            overlay = display.copy()
            cv2.rectangle(overlay, (10, 10), (w-10, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
            
            step_text = f"步骤 {current_step.step_id + 1}/{len(self.disassembly_guide.get_all_steps())}"
            cv2.putText(
                display,
                step_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )
            
            desc_text = current_step.description
            cv2.putText(
                display,
                desc_text,
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
            
            tools_text = f"工具: {', '.join(current_step.tools)}"
            cv2.putText(
                display,
                tools_text,
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )
            
            if current_step.warnings:
                warning_text = f"⚠️ 警告: {current_step.warnings[0]}"
                cv2.putText(
                    display,
                    warning_text,
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 100, 255),
                    1
                )
                
            progress_width = int((w - 40) * progress['progress'])
            cv2.rectangle(display, (20, 125), (w-20, 140), (100, 100, 100), -1)
            cv2.rectangle(display, (20, 125), (20 + progress_width, 140), (0, 255, 0), -1)
            
        return display
        
    def next_disassembly_step(self) -> Optional[DisassemblyStep]:
        return self.disassembly_guide.next_step()
        
    def previous_disassembly_step(self) -> Optional[DisassemblyStep]:
        return self.disassembly_guide.previous_step()
        
    def get_current_step(self) -> Optional[DisassemblyStep]:
        return self.disassembly_guide.get_current_step()
        
    def get_disassembly_progress(self) -> Dict[str, Any]:
        return self.disassembly_guide.get_progress()
        
    def highlight_model(self, model_id: str, highlighted: bool = True):
        self.model_manager.set_model_highlight(model_id, highlighted)
        
    def get_detected_markers(self) -> Dict[int, ARMarker]:
        return self._detected_markers.copy()
        
    def get_status(self) -> Dict[str, Any]:
        return {
            'markers_detected': len(self._detected_markers),
            'models_count': len(self.model_manager.get_all_models()),
            'pipelines_count': len(self._pipelines),
            'guide_active': self.disassembly_guide.is_active(),
            'guide_progress': self.disassembly_guide.get_progress()
        }


import math
