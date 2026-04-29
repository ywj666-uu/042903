import time
import threading
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
import numpy as np
import cv2

try:
    import pyzbar.pyzbar as pyzbar
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False
    print("警告: pyzbar 未安装，二维码识别功能将不可用")

from .events import (
    PartInfo,
    InventoryItem,
    PartType,
    IndustrialEventType
)
from ..events import get_event_bus


@dataclass
class QRCodeData:
    data: str = ""
    part_id: str = ""
    model_number: str = ""
    serial_number: str = ""
    part_type: str = ""
    manufacturer: str = ""
    production_date: str = ""
    expiration_date: str = ""
    additional_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FluorescentMarker:
    marker_id: int = 0
    position: Tuple[float, float] = (0.0, 0.0)
    size: float = 0.0
    color: Tuple[int, int, int] = (0, 255, 0)
    brightness: float = 0.0
    confidence: float = 0.0


@dataclass
class RecognitionResult:
    success: bool = False
    method: str = ""
    part_info: Optional[PartInfo] = None
    qr_data: Optional[QRCodeData] = None
    fluorescent_markers: List[FluorescentMarker] = field(default_factory=list)
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)
    message: str = ""


class QRCodeRecognizer:
    def __init__(self):
        self._decoded_history: deque = deque(maxlen=50)
        self._lock = threading.Lock()
        
    def decode(
        self,
        frame: np.ndarray,
        draw_result: bool = True
    ) -> Tuple[List[QRCodeData], np.ndarray]:
        if not PYZBAR_AVAILABLE:
            return [], frame
            
        display = frame.copy()
        decoded_list = []
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            decoded_objects = pyzbar.decode(gray)
            
            for obj in decoded_objects:
                qr_data = self._parse_qr_data(obj.data.decode('utf-8'))
                decoded_list.append(qr_data)
                
                if draw_result:
                    points = obj.polygon
                    if len(points) > 4:
                        hull = cv2.convexHull(np.array([point for point in points], dtype=np.float32))
                        points = hull
                    
                    n = len(points)
                    for j in range(n):
                        cv2.line(
                            display,
                            points[j],
                            points[(j + 1) % n],
                            (0, 255, 0),
                            3
                        )
                    
                    x, y, w, h = obj.rect
                    cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    
                    cv2.putText(
                        display,
                        qr_data.part_id if qr_data.part_id else qr_data.data,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2
                    )
                    
            if decoded_list:
                with self._lock:
                    self._decoded_history.append({
                        'data': [d.data for d in decoded_list],
                        'timestamp': time.time()
                    })
                    
        except Exception as e:
            print(f"二维码识别错误: {e}")
            
        return decoded_list, display
        
    def _parse_qr_data(self, data: str) -> QRCodeData:
        qr_data = QRCodeData(data=data)
        
        try:
            import json
            parsed = json.loads(data)
            if isinstance(parsed, dict):
                qr_data.part_id = parsed.get('part_id', '')
                qr_data.model_number = parsed.get('model_number', '')
                qr_data.serial_number = parsed.get('serial_number', '')
                qr_data.part_type = parsed.get('part_type', '')
                qr_data.manufacturer = parsed.get('manufacturer', '')
                qr_data.production_date = parsed.get('production_date', '')
                qr_data.expiration_date = parsed.get('expiration_date', '')
                qr_data.additional_info = {k: v for k, v in parsed.items() if k not in [
                    'part_id', 'model_number', 'serial_number', 'part_type',
                    'manufacturer', 'production_date', 'expiration_date'
                ]}
        except json.JSONDecodeError:
            if len(data) > 0:
                if data.startswith('P-') or data.startswith('PART-'):
                    qr_data.part_id = data
                elif data.startswith('M-') or data.startswith('MODEL-'):
                    qr_data.model_number = data
                else:
                    qr_data.part_id = data
                    
        return qr_data
        
    def get_recent_decodes(self, count: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._decoded_history)[-count:]


class FluorescentRecognizer:
    DEFAULT_COLOR_RANGES = {
        'green': {
            'hsv_lower': (35, 50, 50),
            'hsv_upper': (85, 255, 255),
            'color': (0, 255, 0)
        },
        'red': {
            'hsv_lower': (0, 50, 50),
            'hsv_upper': (10, 255, 255),
            'color': (0, 0, 255)
        },
        'blue': {
            'hsv_lower': (100, 50, 50),
            'hsv_upper': (130, 255, 255),
            'color': (255, 0, 0)
        },
        'yellow': {
            'hsv_lower': (20, 50, 50),
            'hsv_upper': (35, 255, 255),
            'color': (0, 255, 255)
        },
        'pink': {
            'hsv_lower': (140, 50, 50),
            'hsv_upper': (170, 255, 255),
            'color': (255, 0, 255)
        }
    }

    def __init__(
        self,
        min_brightness: float = 0.3,
        min_area: int = 100,
        max_area: int = 10000
    ):
        self.min_brightness = min_brightness
        self.min_area = min_area
        self.max_area = max_area
        
        self._color_ranges = self.DEFAULT_COLOR_RANGES.copy()
        self._detection_history: deque = deque(maxlen=50)
        self._lock = threading.Lock()
        
    def add_color_range(
        self,
        name: str,
        hsv_lower: Tuple[int, int, int],
        hsv_upper: Tuple[int, int, int],
        color: Tuple[int, int, int]
    ):
        self._color_ranges[name] = {
            'hsv_lower': hsv_lower,
            'hsv_upper': hsv_upper,
            'color': color
        }
        
    def detect(
        self,
        frame: np.ndarray,
        draw_result: bool = True,
        color_names: Optional[List[str]] = None
    ) -> Tuple[List[FluorescentMarker], np.ndarray]:
        display = frame.copy()
        markers: List[FluorescentMarker] = []
        
        h, w = frame.shape[:2]
        
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            if color_names is None:
                color_names = list(self._color_ranges.keys())
                
            marker_id = 0
            for color_name in color_names:
                if color_name not in self._color_ranges:
                    continue
                    
                color_config = self._color_ranges[color_name]
                
                lower = np.array(color_config['hsv_lower'], dtype=np.uint8)
                upper = np.array(color_config['hsv_upper'], dtype=np.uint8)
                
                mask = cv2.inRange(hsv, lower, upper)
                
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    
                    if self.min_area <= area <= self.max_area:
                        M = cv2.moments(contour)
                        if M["m00"] > 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            
                            mask_region = mask[max(0, cy-10):min(h, cy+10), 
                                             max(0, cx-10):min(w, cx+10)]
                            if mask_region.size > 0:
                                brightness = np.mean(mask_region) / 255.0
                            else:
                                brightness = 0.5
                                
                            if brightness >= self.min_brightness:
                                marker = FluorescentMarker(
                                    marker_id=marker_id,
                                    position=(cx / w, cy / h),
                                    size=np.sqrt(area) / min(w, h),
                                    color=color_config['color'],
                                    brightness=brightness,
                                    confidence=min(1.0, brightness + (area / self.max_area) * 0.5)
                                )
                                markers.append(marker)
                                marker_id += 1
                                
                                if draw_result:
                                    x, y, cw, ch = cv2.boundingRect(contour)
                                    cv2.rectangle(
                                        display,
                                        (x, y),
                                        (x + cw, y + ch),
                                        color_config['color'],
                                        2
                                    )
                                    cv2.circle(display, (cx, cy), 5, color_config['color'], -1)
                                    
                                    label = f"{color_name}: {brightness:.2f}"
                                    cv2.putText(
                                        display,
                                        label,
                                        (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.5,
                                        color_config['color'],
                                        2
                                    )
                                    
            if markers:
                with self._lock:
                    self._detection_history.append({
                        'markers_count': len(markers),
                        'timestamp': time.time()
                    })
                    
        except Exception as e:
            print(f"荧光识别错误: {e}")
            
        return markers, display
        
    def get_detection_history(self, count: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._detection_history)[-count:]


class InventoryManager:
    def __init__(self):
        self._inventory: Dict[str, InventoryItem] = {}
        self._part_database: Dict[str, PartInfo] = {}
        
        self._alert_thresholds = {
            'critical': 0.1,
            'warning': 0.25,
            'normal': 0.5
        }
        
        self._alert_history: deque = deque(maxlen=100)
        self._lock = threading.Lock()
        
    def add_part_to_database(
        self,
        part_id: str,
        part_type: PartType = PartType.OTHER,
        model_number: str = "",
        description: str = "",
        specifications: Dict[str, Any] = None
    ) -> PartInfo:
        part = PartInfo(
            part_id=part_id,
            part_type=part_type,
            model_number=model_number,
            description=description,
            specifications=specifications or {}
        )
        
        with self._lock:
            self._part_database[part_id] = part
            
        return part
        
    def add_inventory_item(
        self,
        part_id: str,
        initial_quantity: int = 0,
        min_threshold: int = 10,
        max_threshold: int = 100,
        location: str = "",
        unit_cost: float = 0.0,
        supplier: str = "",
        lead_time_days: int = 7
    ) -> bool:
        if part_id not in self._part_database:
            print(f"警告: 零件 {part_id} 不在数据库中")
            return False
            
        with self._lock:
            self._inventory[part_id] = InventoryItem(
                part_id=part_id,
                quantity=initial_quantity,
                min_threshold=min_threshold,
                max_threshold=max_threshold,
                location=location,
                unit_cost=unit_cost,
                supplier=supplier,
                lead_time_days=lead_time_days
            )
            
        self._check_alert(part_id)
        return True
        
    def update_quantity(
        self,
        part_id: str,
        quantity_change: int,
        reason: str = ""
    ) -> Tuple[bool, int]:
        with self._lock:
            if part_id not in self._inventory:
                return False, 0
                
            item = self._inventory[part_id]
            old_quantity = item.quantity
            item.quantity = max(0, item.quantity + quantity_change)
            
            if quantity_change > 0:
                item.last_restocked = time.time()
            elif quantity_change < 0:
                item.last_used = time.time()
                
            if reason:
                item.usage_history.append({
                    'timestamp': time.time(),
                    'quantity_change': quantity_change,
                    'reason': reason,
                    'old_quantity': old_quantity,
                    'new_quantity': item.quantity
                })
                
            self._check_alert(part_id)
            
            return True, item.quantity
            
    def _check_alert(self, part_id: str):
        item = self._inventory.get(part_id)
        if not item:
            return
            
        ratio = item.quantity / max(item.min_threshold, 1)
        
        if ratio <= self._alert_thresholds['critical']:
            item.is_alert_active = True
            item.alert_level = 2
            self._add_alert(part_id, 'critical', f"库存严重不足: {item.quantity}")
        elif ratio <= self._alert_thresholds['warning']:
            item.is_alert_active = True
            item.alert_level = 1
            self._add_alert(part_id, 'warning', f"库存不足: {item.quantity}")
        else:
            if item.is_alert_active:
                item.is_alert_active = False
                item.alert_level = 0
                self._add_alert(part_id, 'resolved', f"库存恢复正常: {item.quantity}")
                
    def _add_alert(self, part_id: str, level: str, message: str):
        alert = {
            'part_id': part_id,
            'level': level,
            'message': message,
            'timestamp': time.time()
        }
        self._alert_history.append(alert)
        print(f"[库存警报] {level.upper()}: {part_id} - {message}")
        
    def get_inventory_item(self, part_id: str) -> Optional[InventoryItem]:
        with self._lock:
            return self._inventory.get(part_id)
            
    def get_part_info(self, part_id: str) -> Optional[PartInfo]:
        with self._lock:
            return self._part_database.get(part_id)
            
    def get_all_inventory(self) -> Dict[str, InventoryItem]:
        with self._lock:
            return {k: v for k, v in self._inventory.items()}
            
    def get_active_alerts(self) -> List[Dict[str, Any]]:
        with self._lock:
            alerts = []
            for part_id, item in self._inventory.items():
                if item.is_alert_active:
                    alerts.append({
                        'part_id': part_id,
                        'quantity': item.quantity,
                        'min_threshold': item.min_threshold,
                        'alert_level': item.alert_level,
                        'location': item.location
                    })
            return alerts
            
    def get_alert_history(
        self,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._alert_history)[-limit:]
            
    def get_statistics(self) -> Dict[str, Any]:
        with self._lock:
            total_quantity = sum(item.quantity for item in self._inventory.values())
            total_value = sum(item.quantity * item.unit_cost for item in self._inventory.values())
            active_alerts = sum(1 for item in self._inventory.values() if item.is_alert_active)
            critical_alerts = sum(1 for item in self._inventory.values() if item.alert_level == 2)
            
            return {
                'total_parts': len(self._inventory),
                'total_quantity': total_quantity,
                'total_value_rmb': total_value,
                'active_alerts': active_alerts,
                'critical_alerts': critical_alerts,
                'parts_in_database': len(self._part_database)
            }
            
    def search_parts(
        self,
        query: str,
        search_type: Optional[PartType] = None
    ) -> List[PartInfo]:
        results = []
        query = query.lower()
        
        with self._lock:
            for part_id, part in self._part_database.items():
                if search_type and part.part_type != search_type:
                    continue
                    
                if (query in part_id.lower() or
                    query in part.model_number.lower() or
                    query in part.description.lower()):
                    results.append(part)
                    
        return results
        
    def get_restock_recommendations(self) -> List[Dict[str, Any]]:
        recommendations = []
        
        with self._lock:
            for part_id, item in self._inventory.items():
                if item.is_alert_active:
                    recommended_order = max(
                        item.min_threshold * 2 - item.quantity,
                        item.min_threshold
                    )
                    
                    part = self._part_database.get(part_id)
                    
                    recommendations.append({
                        'part_id': part_id,
                        'part_name': part.description if part else '',
                        'current_quantity': item.quantity,
                        'min_threshold': item.min_threshold,
                        'recommended_order': recommended_order,
                        'supplier': item.supplier,
                        'lead_time_days': item.lead_time_days,
                        'estimated_cost': recommended_order * item.unit_cost,
                        'alert_level': item.alert_level
                    })
                    
        return sorted(recommendations, key=lambda x: x['alert_level'], reverse=True)
        
    def clear_alert(self, part_id: str) -> bool:
        with self._lock:
            if part_id in self._inventory:
                self._inventory[part_id].is_alert_active = False
                self._inventory[part_id].alert_level = 0
                return True
            return False


class PartRecognitionSystem:
    def __init__(self):
        self.qr_recognizer = QRCodeRecognizer()
        self.fluorescent_recognizer = FluorescentRecognizer()
        self.inventory_manager = InventoryManager()
        
        self._is_running = False
        self._recognition_history: deque = deque(maxlen=100)
        
        self.event_bus = get_event_bus()
        
    def initialize_standard_parts(self):
        standard_parts = [
            ('6205', PartType.BEARING, '深沟球轴承 6205', {'内径': 25, '外径': 52, '宽度': 15}),
            ('6305', PartType.BEARING, '深沟球轴承 6305', {'内径': 25, '外径': 62, '宽度': 17}),
            ('NU205', PartType.BEARING, '圆柱滚子轴承 NU205', {'内径': 25, '外径': 52, '宽度': 15}),
            ('M1', PartType.GEAR, '主动齿轮', {'齿数': 20, '模数': 3, '材料': '45钢'}),
            ('M2', PartType.GEAR, '从动齿轮', {'齿数': 40, '模数': 3, '材料': '45钢'}),
            ('Y160M-4', PartType.MOTOR, '三相异步电动机 Y160M-4', {'功率': 11, '转速': 1460, '电压': 380}),
            ('Y132S-4', PartType.MOTOR, '三相异步电动机 Y132S-4', {'功率': 5.5, '转速': 1440, '电压': 380}),
            ('ISG50-160', PartType.PUMP, '离心泵 ISG50-160', {'流量': 12.5, '扬程': 32, '功率': 3}),
            ('ISG65-160', PartType.PUMP, '离心泵 ISG65-160', {'流量': 25, '扬程': 32, '功率': 4}),
            ('Z41H-16C', PartType.VALVE, '闸阀 Z41H-16C', {'公称通径': 50, '公称压力': 16, '材质': '碳钢'}),
            ('J41H-16C', PartType.VALVE, '截止阀 J41H-16C', {'公称通径': 50, '公称压力': 16, '材质': '碳钢'}),
            ('PT100', PartType.SENSOR, 'PT100温度传感器', {'测量范围': '-50~200℃', '精度': 'A级'}),
            ('4-20mA', PartType.SENSOR, '压力变送器', {'测量范围': '0-1MPa', '输出': '4-20mA'}),
        ]
        
        for part_id, part_type, desc, specs in standard_parts:
            self.inventory_manager.add_part_to_database(
                part_id=part_id,
                part_type=part_type,
                description=desc,
                specifications=specs
            )
            
        print(f"已初始化 {len(standard_parts)} 个标准零件")
        
    def initialize_inventory(self):
        inventory_items = [
            ('6205', 50, 20, 200, 'A-01', 120.0, '瓦房店轴承', 3),
            ('6305', 30, 15, 150, 'A-02', 180.0, '瓦房店轴承', 3),
            ('M1', 20, 10, 100, 'B-01', 350.0, '本地齿轮厂', 5),
            ('M2', 15, 8, 80, 'B-02', 400.0, '本地齿轮厂', 5),
            ('Y160M-4', 5, 3, 20, 'C-01', 3500.0, '西门子电机', 7),
            ('ISG50-160', 3, 2, 10, 'D-01', 2800.0, '南方泵业', 7),
            ('Z41H-16C', 40, 20, 100, 'E-01', 280.0, '苏州阀门', 4),
            ('PT100', 100, 50, 500, 'F-01', 85.0, '上海仪表', 2),
        ]
        
        for part_id, qty, min_qty, max_qty, location, cost, supplier, lead_time in inventory_items:
            self.inventory_manager.add_inventory_item(
                part_id=part_id,
                initial_quantity=qty,
                min_threshold=min_qty,
                max_threshold=max_qty,
                location=location,
                unit_cost=cost,
                supplier=supplier,
                lead_time_days=lead_time
            )
            
        print(f"已初始化 {len(inventory_items)} 个库存项目")
        
    def process_frame(
        self,
        frame: np.ndarray,
        enable_qr: bool = True,
        enable_fluorescent: bool = True,
        draw_result: bool = True
    ) -> Tuple[np.ndarray, RecognitionResult]:
        display = frame.copy()
        result = RecognitionResult()
        
        qr_data_list = []
        if enable_qr:
            qr_data_list, display = self.qr_recognizer.decode(display, draw_result)
            
            if qr_data_list:
                result.qr_data = qr_data_list[0]
                result.method = 'qrcode'
                
                for qr_data in qr_data_list:
                    part = self.inventory_manager.get_part_info(qr_data.part_id)
                    if part:
                        result.part_info = part
                        result.success = True
                        result.confidence = 0.95
                        
                        inventory = self.inventory_manager.get_inventory_item(qr_data.part_id)
                        if inventory:
                            result.message = f"识别成功: {part.description} | 库存: {inventory.quantity}"
                        else:
                            result.message = f"识别成功: {part.description}"
                            
                        break
                        
        fluorescent_markers = []
        if enable_fluorescent:
            fluorescent_markers, display = self.fluorescent_recognizer.detect(display, draw_result)
            result.fluorescent_markers = fluorescent_markers
            
            if fluorescent_markers and not result.success:
                result.method = 'fluorescent'
                result.confidence = 0.7
                result.message = f"检测到 {len(fluorescent_markers)} 个荧光标记"
                
        if qr_data_list or fluorescent_markers:
            self._recognition_history.append({
                'timestamp': time.time(),
                'qr_count': len(qr_data_list),
                'fluorescent_count': len(fluorescent_markers),
                'success': result.success
            })
            
        return display, result
        
    def use_part(
        self,
        part_id: str,
        quantity: int = 1,
        reason: str = "维修使用"
    ) -> Tuple[bool, int]:
        return self.inventory_manager.update_quantity(part_id, -quantity, reason)
        
    def restock_part(
        self,
        part_id: str,
        quantity: int = 1,
        reason: str = "库存补充"
    ) -> Tuple[bool, int]:
        return self.inventory_manager.update_quantity(part_id, quantity, reason)
        
    def get_status(self) -> Dict[str, Any]:
        stats = self.inventory_manager.get_statistics()
        alerts = self.inventory_manager.get_active_alerts()
        
        return {
            'inventory_stats': stats,
            'active_alerts': alerts,
            'alert_count': len(alerts),
            'recognition_history_count': len(self._recognition_history)
        }
        
    def get_restock_recommendations(self) -> List[Dict[str, Any]]:
        return self.inventory_manager.get_restock_recommendations()
