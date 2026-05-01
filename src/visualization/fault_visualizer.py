import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time


@dataclass
class FaultRegion:
    region_id: str = ""
    
    x: float = 0.0
    y: float = 0.0
    width: float = 0.1
    height: float = 0.1
    
    center_x: float = 0.0
    center_y: float = 0.0
    
    severity: int = 1
    confidence: float = 0.0
    
    fault_type: str = ""
    fault_description: str = ""
    
    temperature_gradient: float = 0.0
    vibration_intensity: float = 0.0
    
    color: Tuple[int, int, int] = (0, 0, 255)
    pulse_rate: float = 1.0
    
    _pulse_phase: float = 0.0


@dataclass
class ThermalOverlay:
    overlay_id: str = ""
    
    heatmap: np.ndarray = field(default_factory=lambda: np.array([]))
    mask: np.ndarray = field(default_factory=lambda: np.array([]))
    
    min_temp: float = 20.0
    max_temp: float = 80.0
    
    alpha: float = 0.6
    color_map: int = cv2.COLORMAP_JET


@dataclass
class FlowVector:
    vector_id: str = ""
    
    start_x: float = 0.0
    start_y: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    
    magnitude: float = 0.0
    angle: float = 0.0
    
    color: Tuple[int, int, int] = (0, 255, 0)


class OpticalFlowAnalyzer:
    def __init__(
        self,
        window_size: int = 15,
        max_level: int = 3,
        criteria_epsilon: float = 0.03,
        criteria_max_iter: int = 10
    ):
        self.window_size = window_size
        self.max_level = max_level
        
        self.criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            criteria_max_iter,
            criteria_epsilon
        )
        
        self._previous_gray: Optional[np.ndarray] = None
        self._previous_points: Optional[np.ndarray] = None
        
        self._flow_vectors: List[FlowVector] = []
        
        self._flow_history: deque = deque(maxlen=30)
        
    def process_frame(
        self,
        frame: np.ndarray,
        use_dense: bool = False
    ) -> Tuple[List[FlowVector], Optional[np.ndarray]]:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
            
        if self._previous_gray is None:
            self._previous_gray = gray.copy()
            self._previous_points = self._detect_good_features(gray)
            return [], None
            
        if use_dense:
            flow = self._calculate_dense_flow(self._previous_gray, gray)
            vectors = self._dense_flow_to_vectors(flow)
        else:
            vectors, status = self._calculate_sparse_flow(
                self._previous_gray,
                gray,
                self._previous_points
            )
            
            if self._previous_points is None or len(self._previous_points) < 10:
                self._previous_points = self._detect_good_features(gray)
                
        self._flow_vectors = vectors
        
        self._flow_history.append({
            'timestamp': time.time(),
            'vectors_count': len(vectors),
            'avg_magnitude': np.mean([v.magnitude for v in vectors]) if vectors else 0
        })
        
        flow_visualization = self._visualize_flow(frame, vectors, use_dense)
        
        self._previous_gray = gray.copy()
        
        return vectors, flow_visualization
        
    def _detect_good_features(self, gray: np.ndarray) -> np.ndarray:
        try:
            points = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=100,
                qualityLevel=0.3,
                minDistance=7,
                blockSize=7
            )
            return points if points is not None else np.array([])
        except Exception:
            return np.array([])
            
    def _calculate_sparse_flow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_points: np.ndarray
    ) -> Tuple[List[FlowVector], np.ndarray]:
        vectors = []
        
        if prev_points is None or len(prev_points) == 0:
            return vectors, np.array([])
            
        try:
            curr_points, status, err = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                curr_gray,
                prev_points,
                None,
                winSize=(self.window_size, self.window_size),
                maxLevel=self.max_level,
                criteria=self.criteria
            )
            
            if curr_points is not None:
                good_new = curr_points[status == 1]
                good_old = prev_points[status == 1]
                
                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = new.ravel()
                    c, d = old.ravel()
                    
                    dx = a - c
                    dy = b - d
                    
                    magnitude = np.sqrt(dx ** 2 + dy ** 2)
                    angle = np.arctan2(dy, dx)
                    
                    if magnitude > 1.0:
                        vector = FlowVector(
                            vector_id=f"flow_{i}",
                            start_x=c,
                            start_y=d,
                            dx=dx,
                            dy=dy,
                            magnitude=magnitude,
                            angle=angle,
                            color=self._get_flow_color(magnitude)
                        )
                        vectors.append(vector)
                        
        except Exception as e:
            print(f"光流计算错误: {e}")
            
        return vectors, status
        
    def _calculate_dense_flow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray
    ) -> np.ndarray:
        try:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                curr_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            return flow
        except Exception:
            return np.array([])
            
    def _dense_flow_to_vectors(self, flow: np.ndarray) -> List[FlowVector]:
        vectors = []
        
        if flow is None or len(flow) == 0:
            return vectors
            
        step = 16
        h, w = flow.shape[:2]
        
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                magnitude = np.sqrt(fx ** 2 + fy ** 2)
                
                if magnitude > 0.5:
                    vector = FlowVector(
                        vector_id=f"dense_{x}_{y}",
                        start_x=x,
                        start_y=y,
                        dx=fx,
                        dy=fy,
                        magnitude=magnitude,
                        angle=np.arctan2(fy, fx),
                        color=self._get_flow_color(magnitude)
                    )
                    vectors.append(vector)
                    
        return vectors
        
    def _get_flow_color(self, magnitude: float) -> Tuple[int, int, int]:
        if magnitude < 2.0:
            return (0, 255, 0)
        elif magnitude < 5.0:
            return (0, 255, 255)
        elif magnitude < 10.0:
            return (0, 165, 255)
        else:
            return (0, 0, 255)
            
    def _visualize_flow(
        self,
        frame: np.ndarray,
        vectors: List[FlowVector],
        is_dense: bool
    ) -> np.ndarray:
        visualization = frame.copy()
        
        for vec in vectors[:100]:
            start_pt = (int(vec.start_x), int(vec.start_y))
            end_pt = (int(vec.start_x + vec.dx), int(vec.start_y + vec.dy))
            
            cv2.arrowedLine(
                visualization,
                start_pt,
                end_pt,
                vec.color,
                2,
                tipLength=0.3
            )
            
        return visualization
        
    def get_flow_statistics(self) -> Dict[str, Any]:
        if not self._flow_vectors:
            return {}
            
        magnitudes = [v.magnitude for v in self._flow_vectors]
        angles = [v.angle for v in self._flow_vectors]
        
        return {
            'vector_count': len(self._flow_vectors),
            'avg_magnitude': np.mean(magnitudes) if magnitudes else 0,
            'max_magnitude': np.max(magnitudes) if magnitudes else 0,
            'min_magnitude': np.min(magnitudes) if magnitudes else 0,
            'avg_angle': np.mean(angles) if angles else 0
        }
        
    def reset(self):
        self._previous_gray = None
        self._previous_points = None
        self._flow_vectors.clear()
        self._flow_history.clear()


class ThermalAnalyzer:
    TEMP_COLOR_MAP = {
        'jet': cv2.COLORMAP_JET,
        'hot': cv2.COLORMAP_HOT,
        'coolwarm': None
    }

    def __init__(
        self,
        min_temperature: float = 20.0,
        max_temperature: float = 80.0,
        colormap: str = 'jet',
        alpha: float = 0.6
    ):
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.colormap = colormap
        self.alpha = alpha
        
        self._reference_frame: Optional[np.ndarray] = None
        self._thermal_overlays: Dict[str, ThermalOverlay] = {}
        
    def set_reference(self, frame: np.ndarray):
        if len(frame.shape) == 3:
            self._reference_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            self._reference_frame = frame.astype(np.float32)
            
    def analyze_frame(
        self,
        frame: np.ndarray,
        use_reference_diff: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = frame.astype(np.float32)
            
        if use_reference_diff and self._reference_frame is not None:
            diff = cv2.absdiff(gray, self._reference_frame)
        else:
            diff = gray - np.min(gray)
            
        normalized = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        if self.colormap == 'coolwarm':
            heatmap = self._create_coolwarm_colormap(normalized)
        else:
            cv_cmap = self.TEMP_COLOR_MAP.get(self.colormap, cv2.COLORMAP_JET)
            heatmap = cv2.applyColorMap(normalized, cv_cmap)
            
        overlay = cv2.addWeighted(frame, 1 - self.alpha, heatmap, self.alpha, 0)
        
        stats = self._calculate_thermal_statistics(diff)
        
        return heatmap, overlay, stats
        
    def _create_coolwarm_colormap(self, normalized: np.ndarray) -> np.ndarray:
        h, w = normalized.shape
        heatmap = np.zeros((h, w, 3), dtype=np.uint8)
        
        for i in range(h):
            for j in range(w):
                val = normalized[i, j] / 255.0
                
                if val < 0.25:
                    t = val / 0.25
                    heatmap[i, j] = [0, 0, int(128 + t * 127)]
                elif val < 0.5:
                    t = (val - 0.25) / 0.25
                    heatmap[i, j] = [0, int(t * 255), 255]
                elif val < 0.75:
                    t = (val - 0.5) / 0.25
                    heatmap[i, j] = [0, 255, int(255 - t * 255)]
                else:
                    t = (val - 0.75) / 0.25
                    heatmap[i, j] = [int(t * 255), 255, 0]
                    
        return heatmap
        
    def _calculate_thermal_statistics(self, diff: np.ndarray) -> Dict[str, Any]:
        temp_range = self.max_temperature - self.min_temperature
        
        avg_temp = self.min_temperature + (np.mean(diff) / 255.0) * temp_range
        max_temp = self.min_temperature + (np.max(diff) / 255.0) * temp_range
        min_temp = self.min_temperature + (np.min(diff) / 255.0) * temp_range
        
        hot_mask = diff > np.percentile(diff, 90)
        cold_mask = diff < np.percentile(diff, 10)
        
        hot_regions = np.sum(hot_mask)
        cold_regions = np.sum(cold_mask)
        
        return {
            'avg_temperature': float(avg_temp),
            'max_temperature': float(max_temp),
            'min_temperature': float(min_temp),
            'hot_region_count': int(hot_regions),
            'cold_region_count': int(cold_regions),
            'total_pixels': int(diff.size),
            'temperature_range': float(temp_range)
        }
        
    def find_hot_regions(
        self,
        frame: np.ndarray,
        threshold_percentile: float = 90.0,
        min_area: int = 100
    ) -> List[FaultRegion]:
        regions = []
        
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
            
        threshold = np.percentile(gray, threshold_percentile)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        h, w = gray.shape
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
                
            x, y, cw, ch = cv2.boundingRect(contour)
            
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], 0, 255, -1)
            
            mean_val = cv2.mean(gray, mask=mask)[0]
            
            severity = 1
            if mean_val > np.percentile(gray, 95):
                severity = 3
            elif mean_val > np.percentile(gray, 90):
                severity = 2
                
            region = FaultRegion(
                region_id=f"hot_{i}",
                x=x / w,
                y=y / h,
                width=cw / w,
                height=ch / h,
                center_x=(x + cw / 2) / w,
                center_y=(y + ch / 2) / h,
                severity=severity,
                confidence=min(1.0, mean_val / 255.0),
                fault_type="过热区域",
                fault_description=f"检测到温度异常区域，平均亮度: {mean_val:.1f}",
                temperature_gradient=mean_val - np.mean(gray),
                color=(0, 0, 255) if severity == 3 else (0, 165, 255) if severity == 2 else (0, 255, 255)
            )
            regions.append(region)
            
        return sorted(regions, key=lambda r: r.severity, reverse=True)
        
    def add_fault_overlay(
        self,
        frame: np.ndarray,
        regions: List[FaultRegion],
        draw_pulse: bool = True
    ) -> np.ndarray:
        overlay = frame.copy()
        h, w = frame.shape[:2]
        
        current_time = time.time()
        
        for region in regions:
            x = int(region.x * w)
            y = int(region.y * h)
            cw = int(region.width * w)
            ch = int(region.height * h)
            cx = int(region.center_x * w)
            cy = int(region.center_y * h)
            
            alpha = 0.3 + region.severity * 0.15
            
            if draw_pulse:
                pulse_phase = (current_time * region.pulse_rate) % (2 * np.pi)
                pulse_scale = 1.0 + 0.1 * np.sin(pulse_phase)
                
                pulse_x = int(cx - cw * pulse_scale / 2)
                pulse_y = int(cy - ch * pulse_scale / 2)
                pulse_cw = int(cw * pulse_scale)
                pulse_ch = int(ch * pulse_scale)
                
                pulse_overlay = overlay.copy()
                cv2.rectangle(pulse_overlay, (pulse_x, pulse_y), (pulse_x + pulse_cw, pulse_y + pulse_ch), region.color, -1)
                cv2.addWeighted(pulse_overlay, alpha * 0.5, overlay, 1 - alpha * 0.5, 0, overlay)
                
            rect_overlay = overlay.copy()
            cv2.rectangle(rect_overlay, (x, y), (x + cw, y + ch), region.color, -1)
            cv2.addWeighted(rect_overlay, alpha, overlay, 1 - alpha, 0, overlay)
            
            cv2.rectangle(overlay, (x, y), (x + cw, y + ch), region.color, 2)
            
            severity_text = {1: "轻微", 2: "中等", 3: "严重"}.get(region.severity, "未知")
            label = f"{region.fault_type} - {severity_text}"
            
            cv2.putText(
                overlay,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                region.color,
                2
            )
            
            confidence_text = f"置信度: {region.confidence:.0%}"
            cv2.putText(
                overlay,
                confidence_text,
                (x, y + ch + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                region.color,
                1
            )
            
        return overlay
        
    def reset(self):
        self._reference_frame = None
        self._thermal_overlays.clear()


class InternalFaultVisualizer:
    def __init__(
        self,
        vibration_intensity_weight: float = 0.5,
        temperature_weight: float = 0.5,
        alpha: float = 0.5
    ):
        self.vibration_weight = vibration_intensity_weight
        self.temperature_weight = temperature_weight
        self.alpha = alpha
        
        self._vibration_history: deque = deque(maxlen=50)
        self._temperature_history: deque = deque(maxlen=50)
        
        self._optical_flow = OpticalFlowAnalyzer()
        self._thermal_analyzer = ThermalAnalyzer()
        
    def process_frame(
        self,
        frame: np.ndarray,
        vibration_data: Optional[Dict[str, Any]] = None,
        temperature_data: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        result = frame.copy()
        
        flow_vectors, flow_vis = self._optical_flow.process_frame(frame, use_dense=False)
        
        heatmap, thermal_overlay, thermal_stats = self._thermal_analyzer.analyze_frame(frame)
        
        fault_regions = self._detect_internal_faults(
            frame,
            flow_vectors,
            thermal_stats,
            vibration_data
        )
        
        result = self._thermal_analyzer.add_fault_overlay(result, fault_regions)
        
        fault_summary = self._generate_fault_summary(fault_regions, thermal_stats, flow_vectors)
        
        result = self._draw_fault_indicator(result, fault_summary)
        
        return result, fault_summary
        
    def _detect_internal_faults(
        self,
        frame: np.ndarray,
        flow_vectors: List[FlowVector],
        thermal_stats: Dict[str, Any],
        vibration_data: Optional[Dict[str, Any]]
    ) -> List[FaultRegion]:
        regions = []
        
        hot_regions = self._thermal_analyzer.find_hot_regions(frame, threshold_percentile=85)
        regions.extend(hot_regions)
        
        if flow_vectors:
            anomaly_vectors = [v for v in flow_vectors if v.magnitude > 5.0]
            
            if anomaly_vectors:
                h, w = frame.shape[:2]
                
                for vec in anomaly_vectors[:5]:
                    region = FaultRegion(
                        region_id=f"vibration_{vec.vector_id}",
                        x=(vec.start_x - 20) / w,
                        y=(vec.start_y - 20) / h,
                        width=40 / w,
                        height=40 / h,
                        center_x=vec.start_x / w,
                        center_y=vec.start_y / h,
                        severity=2 if vec.magnitude > 10.0 else 1,
                        confidence=min(1.0, vec.magnitude / 15.0),
                        fault_type="异常振动",
                        fault_description=f"检测到异常运动，速度: {vec.magnitude:.1f}",
                        vibration_intensity=vec.magnitude,
                        color=(255, 0, 255)
                    )
                    regions.append(region)
                    
        if vibration_data:
            rms_value = vibration_data.get('rms_value', 0)
            kurtosis = vibration_data.get('kurtosis', 3.0)
            
            if kurtosis > 5.0 or rms_value > 0.15:
                h, w = frame.shape[:2]
                severity = 3 if kurtosis > 7.0 else 2
                
                region = FaultRegion(
                    region_id=f"vib_diag_{int(time.time())}",
                    x=0.4,
                    y=0.4,
                    width=0.2,
                    height=0.2,
                    center_x=0.5,
                    center_y=0.5,
                    severity=severity,
                    confidence=min(1.0, kurtosis / 10.0),
                    fault_type="轴承/齿轮故障",
                    fault_description=f"峭度: {kurtosis:.1f}, RMS: {rms_value:.4f}",
                    vibration_intensity=rms_value,
                    color=(255, 0, 0)
                )
                regions.append(region)
                
        return sorted(regions, key=lambda r: r.severity, reverse=True)
        
    def _generate_fault_summary(
        self,
        regions: List[FaultRegion],
        thermal_stats: Dict[str, Any],
        flow_vectors: List[FlowVector]
    ) -> Dict[str, Any]:
        critical_count = sum(1 for r in regions if r.severity == 3)
        warning_count = sum(1 for r in regions if r.severity == 2)
        minor_count = sum(1 for r in regions if r.severity == 1)
        
        avg_temp = thermal_stats.get('avg_temperature', 25.0)
        max_temp = thermal_stats.get('max_temperature', 25.0)
        
        avg_flow = np.mean([v.magnitude for v in flow_vectors]) if flow_vectors else 0.0
        
        overall_severity = 0
        if critical_count > 0:
            overall_severity = 3
        elif warning_count > 0:
            overall_severity = 2
        elif minor_count > 0:
            overall_severity = 1
            
        status_text = "正常"
        status_color = (0, 255, 0)
        if overall_severity == 3:
            status_text = "严重"
            status_color = (0, 0, 255)
        elif overall_severity == 2:
            status_text = "警告"
            status_color = (0, 165, 255)
        elif overall_severity == 1:
            status_text = "注意"
            status_color = (0, 255, 255)
            
        return {
            'overall_severity': overall_severity,
            'status_text': status_text,
            'status_color': status_color,
            'critical_count': critical_count,
            'warning_count': warning_count,
            'minor_count': minor_count,
            'total_regions': len(regions),
            'avg_temperature': avg_temp,
            'max_temperature': max_temp,
            'avg_flow_magnitude': avg_flow,
            'fault_regions': [
                {
                    'type': r.fault_type,
                    'severity': r.severity,
                    'confidence': r.confidence,
                    'description': r.fault_description
                }
                for r in regions
            ]
        }
        
    def _draw_fault_indicator(
        self,
        frame: np.ndarray,
        summary: Dict[str, Any]
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        
        status_text = summary.get('status_text', '正常')
        status_color = summary.get('status_color', (0, 255, 0))
        severity = summary.get('overall_severity', 0)
        
        box_h = 80
        box_y = 10
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, box_y), (w - 10, box_y + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        status_size = 1.2
        status_thickness = 2
        status_x = 30
        status_y = box_y + 50
        
        cv2.putText(
            frame,
            f"内部故障诊断: {status_text}",
            (status_x, status_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            status_size,
            status_color,
            status_thickness
        )
        
        critical = summary.get('critical_count', 0)
        warning = summary.get('warning_count', 0)
        minor = summary.get('minor_count', 0)
        
        info_text = f"严重: {critical} | 警告: {warning} | 注意: {minor}"
        cv2.putText(
            frame,
            info_text,
            (status_x, status_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )
        
        if severity > 0:
            max_temp = summary.get('max_temperature', 25.0)
            avg_flow = summary.get('avg_flow_magnitude', 0.0)
            
            stats_text = f"最高温度: {max_temp:.1f}°C | 异常运动: {avg_flow:.1f}"
            cv2.putText(
                frame,
                stats_text,
                (status_x, status_y + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )
            
        return frame
        
    def set_reference_frame(self, frame: np.ndarray):
        self._thermal_analyzer.set_reference(frame)
        
    def reset(self):
        self._optical_flow.reset()
        self._thermal_analyzer.reset()
        self._vibration_history.clear()
        self._temperature_history.clear()
