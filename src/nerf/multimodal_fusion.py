import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time


@dataclass
class MultimodalFrame:
    timestamp: float = field(default_factory=time.time)
    
    visible_image: np.ndarray = field(default_factory=lambda: np.array([]))
    thermal_image: np.ndarray = field(default_factory=lambda: np.array([]))
    
    visible_features: np.ndarray = field(default_factory=lambda: np.array([]))
    thermal_features: np.ndarray = field(default_factory=lambda: np.array([]))
    
    fused_features: np.ndarray = field(default_factory=lambda: np.array([]))
    
    camera_pose: np.ndarray = field(default_factory=lambda: np.eye(4))
    depth_map: np.ndarray = field(default_factory=lambda: np.array([]))
    
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FusionResult:
    fused_image: np.ndarray = field(default_factory=lambda: np.array([]))
    temperature_map: np.ndarray = field(default_factory=lambda: np.array([]))
    
    anomaly_regions: List[Dict[str, Any]] = field(default_factory=list)
    semantic_regions: List[Dict[str, Any]] = field(default_factory=list)
    
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)


class ThermalCameraSimulator:
    TEMP_WINDOW_SIZE = 5

    def __init__(
        self,
        min_temperature: float = 20.0,
        max_temperature: float = 80.0,
        noise_level: float = 0.5
    ):
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.noise_level = noise_level
        
        self._temperature_baseline: Optional[np.ndarray] = None
        self._hotspot_positions: List[Dict[str, Any]] = []
        
        self._temperature_history: deque = deque(maxlen=self.TEMP_WINDOW_SIZE)
        
    def set_baseline(self, visible_image: np.ndarray):
        if len(visible_image.shape) == 3:
            gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = visible_image.copy()
            
        normalized = gray.astype(np.float32) / 255.0
        
        self._temperature_baseline = self.min_temperature + normalized * 10.0
        
    def add_hotspot(
        self,
        x: int,
        y: int,
        radius: int,
        temperature: float,
        duration: float = 5.0
    ):
        self._hotspot_positions.append({
            'x': x,
            'y': y,
            'radius': radius,
            'temperature': temperature,
            'start_time': time.time(),
            'duration': duration
        })
        
    def generate_thermal_from_visible(
        self,
        visible_image: np.ndarray,
        add_noise: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = visible_image.shape[:2]
        
        if self._temperature_baseline is None:
            self.set_baseline(visible_image)
            
        if len(visible_image.shape) == 3:
            gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = visible_image.copy()
            
        temperature_map = self._temperature_baseline.copy() if self._temperature_baseline is not None else np.full((h, w), 25.0, dtype=np.float32)
        
        intensity_factor = gray.astype(np.float32) / 255.0
        
        current_time = time.time()
        active_hotspots = []
        
        for hotspot in self._hotspot_positions:
            elapsed = current_time - hotspot['start_time']
            if elapsed < hotspot['duration']:
                active_hotspots.append(hotspot)
                
        self._hotspot_positions = active_hotspots
        
        for hotspot in active_hotspots:
            y, x = np.ogrid[:h, :w]
            dist = np.sqrt((x - hotspot['x']) ** 2 + (y - hotspot['y']) ** 2)
            
            mask = dist <= hotspot['radius']
            
            falloff = 1.0 - (dist[mask] / hotspot['radius']) ** 2
            
            elapsed = current_time - hotspot['start_time']
            time_factor = 1.0 - (elapsed / hotspot['duration']) * 0.5
            
            temp_increase = (hotspot['temperature'] - 25.0) * falloff * time_factor
            
            temperature_map[mask] += temp_increase
            
        edge_kernel = np.array([
            [-1, -1, -1],
            [-1,  8, -1],
            [-1, -1, -1]
        ], dtype=np.float32)
        
        edges = cv2.filter2D(gray.astype(np.float32), -1, edge_kernel)
        edges = np.abs(edges)
        
        edge_temp_factor = edges / np.max(edges) if np.max(edges) > 0 else 0.0
        temperature_map += edge_temp_factor * 3.0
        
        if add_noise and self.noise_level > 0:
            noise = np.random.normal(0, self.noise_level, temperature_map.shape).astype(np.float32)
            temperature_map += noise
            
        temperature_map = np.clip(temperature_map, self.min_temperature, self.max_temperature)
        
        self._temperature_history.append(temperature_map.copy())
        
        if len(self._temperature_history) > 1:
            smoothed = np.mean(np.array(self._temperature_history), axis=0)
            temperature_map = 0.7 * temperature_map + 0.3 * smoothed
            
        normalized_temp = ((temperature_map - self.min_temperature) / 
                          (self.max_temperature - self.min_temperature) * 255.0)
        normalized_temp = np.clip(normalized_temp, 0, 255).astype(np.uint8)
        
        thermal_image = cv2.applyColorMap(normalized_temp, cv2.COLORMAP_JET)
        
        return thermal_image, temperature_map
        
    def reset(self):
        self._temperature_baseline = None
        self._hotspot_positions.clear()
        self._temperature_history.clear()


class MultimodalFusionEngine:
    FUSION_WEIGHT_VISIBLE = 0.6
    FUSION_WEIGHT_THERMAL = 0.4

    def __init__(
        self,
        camera_width: int = 640,
        camera_height: int = 480,
        use_thermal_simulator: bool = True
    ):
        self.camera_width = camera_width
        self.camera_height = camera_height
        
        self.thermal_simulator = ThermalCameraSimulator() if use_thermal_simulator else None
        
        self._homography_matrix: Optional[np.ndarray] = None
        self._calibration_points_visible: List[Tuple[int, int]] = []
        self._calibration_points_thermal: List[Tuple[int, int]] = []
        
        self._fusion_history: deque = deque(maxlen=10)
        
    def calibrate_extrinsics(
        self,
        visible_image: np.ndarray,
        thermal_image: np.ndarray,
        board_size: Tuple[int, int] = (6, 4),
        square_size: float = 0.03
    ) -> bool:
        if len(visible_image.shape) == 3:
            visible_gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
        else:
            visible_gray = visible_image.copy()
            
        if len(thermal_image.shape) == 3:
            thermal_gray = cv2.cvtColor(thermal_image, cv2.COLOR_BGR2GRAY)
        else:
            thermal_gray = thermal_image.copy()
            
        ret_visible, corners_visible = cv2.findChessboardCorners(
            visible_gray, board_size, None
        )
        
        ret_thermal, corners_thermal = cv2.findChessboardCorners(
            thermal_gray, board_size, None
        )
        
        if ret_visible and ret_thermal:
            points_visible = corners_visible.reshape(-1, 2)
            points_thermal = corners_thermal.reshape(-1, 2)
            
            H, status = cv2.findHomography(
                points_thermal, points_visible, cv2.RANSAC, 5.0
            )
            
            if H is not None:
                self._homography_matrix = H
                return True
                
        return False
        
    def set_homography(self, homography: np.ndarray):
        self._homography_matrix = homography.copy()
        
    def align_images(
        self,
        visible_image: np.ndarray,
        thermal_image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._homography_matrix is None:
            h, w = visible_image.shape[:2]
            self._homography_matrix = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)
            
        h, w = visible_image.shape[:2]
        
        aligned_thermal = cv2.warpPerspective(
            thermal_image, self._homography_matrix, (w, h)
        )
        
        return visible_image, aligned_thermal
        
    def fuse_images(
        self,
        visible_image: np.ndarray,
        thermal_image: np.ndarray,
        temperature_map: Optional[np.ndarray] = None,
        fusion_method: str = 'weighted'
    ) -> FusionResult:
        h, w = visible_image.shape[:2]
        
        visible_aligned, thermal_aligned = self.align_images(visible_image, thermal_image)
        
        if temperature_map is None:
            if self.thermal_simulator and self.thermal_simulator._temperature_baseline is not None:
                temperature_map = self.thermal_simulator._temperature_baseline
            else:
                if len(thermal_aligned.shape) == 3:
                    thermal_gray = cv2.cvtColor(thermal_aligned, cv2.COLOR_BGR2GRAY)
                else:
                    thermal_gray = thermal_aligned.copy()
                    
                temperature_map = 20.0 + (thermal_gray.astype(np.float32) / 255.0) * 60.0
                
        if fusion_method == 'weighted':
            fused_image = self._fuse_weighted(visible_aligned, thermal_aligned)
        elif fusion_method == 'max':
            fused_image = self._fuse_max(visible_aligned, thermal_aligned)
        elif fusion_method == 'feature_based':
            fused_image = self._fuse_feature_based(visible_aligned, thermal_aligned)
        else:
            fused_image = self._fuse_weighted(visible_aligned, thermal_aligned)
            
        anomaly_regions = self._detect_anomalies(temperature_map, visible_aligned)
        
        semantic_regions = self._semantic_segmentation(visible_aligned, temperature_map)
        
        confidence = self._calculate_fusion_confidence(visible_aligned, thermal_aligned)
        
        result = FusionResult(
            fused_image=fused_image,
            temperature_map=temperature_map,
            anomaly_regions=anomaly_regions,
            semantic_regions=semantic_regions,
            confidence=confidence
        )
        
        self._fusion_history.append({
            'timestamp': time.time(),
            'confidence': confidence,
            'anomaly_count': len(anomaly_regions)
        })
        
        return result
        
    def _fuse_weighted(
        self,
        visible: np.ndarray,
        thermal: np.ndarray
    ) -> np.ndarray:
        if len(visible.shape) == 3:
            visible_float = visible.astype(np.float32)
        else:
            visible_float = cv2.cvtColor(visible, cv2.COLOR_GRAY2BGR).astype(np.float32)
            
        if len(thermal.shape) == 3:
            thermal_float = thermal.astype(np.float32)
        else:
            thermal_float = cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR).astype(np.float32)
            
        fused = (self.FUSION_WEIGHT_VISIBLE * visible_float + 
                 self.FUSION_WEIGHT_THERMAL * thermal_float)
        
        return np.clip(fused, 0, 255).astype(np.uint8)
        
    def _fuse_max(
        self,
        visible: np.ndarray,
        thermal: np.ndarray
    ) -> np.ndarray:
        if len(visible.shape) == 2:
            visible = cv2.cvtColor(visible, cv2.COLOR_GRAY2BGR)
        if len(thermal.shape) == 2:
            thermal = cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR)
            
        return np.maximum(visible, thermal)
        
    def _fuse_feature_based(
        self,
        visible: np.ndarray,
        thermal: np.ndarray
    ) -> np.ndarray:
        if len(visible.shape) == 3:
            visible_gray = cv2.cvtColor(visible, cv2.COLOR_BGR2GRAY)
        else:
            visible_gray = visible.copy()
            visible = cv2.cvtColor(visible, cv2.COLOR_GRAY2BGR)
            
        if len(thermal.shape) == 3:
            thermal_gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
        else:
            thermal_gray = thermal.copy()
            thermal = cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR)
            
        laplacian_visible = cv2.Laplacian(visible_gray.astype(np.float32), -1)
        laplacian_thermal = cv2.Laplacian(thermal_gray.astype(np.float32), -1)
        
        weight_visible = np.abs(laplacian_visible)
        weight_thermal = np.abs(laplacian_thermal)
        
        weight_sum = weight_visible + weight_thermal + 1e-10
        weight_visible_normalized = weight_visible / weight_sum
        weight_thermal_normalized = weight_thermal / weight_sum
        
        fused = np.zeros_like(visible, dtype=np.float32)
        
        for channel in range(3):
            fused[:, :, channel] = (
                weight_visible_normalized * visible[:, :, channel].astype(np.float32) +
                weight_thermal_normalized * thermal[:, :, channel].astype(np.float32)
            )
            
        return np.clip(fused, 0, 255).astype(np.uint8)
        
    def _detect_anomalies(
        self,
        temperature_map: np.ndarray,
        visible_image: np.ndarray
    ) -> List[Dict[str, Any]]:
        anomalies = []
        
        if temperature_map.size == 0:
            return anomalies
            
        h, w = temperature_map.shape[:2]
        
        mean_temp = np.mean(temperature_map)
        std_temp = np.std(temperature_map)
        
        hot_threshold = mean_temp + 2.0 * std_temp
        cold_threshold = mean_temp - 2.0 * std_temp
        
        hot_mask = temperature_map > hot_threshold
        cold_mask = temperature_map < cold_threshold
        
        kernel = np.ones((5, 5), np.uint8)
        
        hot_mask_clean = cv2.morphologyEx(hot_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        cold_mask_clean = cv2.morphologyEx(cold_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        
        hot_contours, _ = cv2.findContours(hot_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in hot_contours:
            area = cv2.contourArea(contour)
            if area < 100:
                continue
                
            x, y, cw, ch = cv2.boundingRect(contour)
            
            mask_region = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask_region, [contour], 0, 255, -1)
            
            region_temps = temperature_map[mask_region > 0]
            
            if len(region_temps) > 0:
                max_temp = np.max(region_temps)
                mean_region_temp = np.mean(region_temps)
                
                anomaly = {
                    'type': 'hotspot',
                    'x': x,
                    'y': y,
                    'width': cw,
                    'height': ch,
                    'center_x': x + cw // 2,
                    'center_y': y + ch // 2,
                    'max_temperature': float(max_temp),
                    'mean_temperature': float(mean_region_temp),
                    'temperature_delta': float(mean_region_temp - mean_temp),
                    'area': float(area),
                    'severity': self._calculate_anomaly_severity(mean_region_temp, mean_temp),
                    'contour': contour
                }
                
                anomalies.append(anomaly)
                
        cold_contours, _ = cv2.findContours(cold_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in cold_contours:
            area = cv2.contourArea(contour)
            if area < 100:
                continue
                
            x, y, cw, ch = cv2.boundingRect(contour)
            
            mask_region = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask_region, [contour], 0, 255, -1)
            
            region_temps = temperature_map[mask_region > 0]
            
            if len(region_temps) > 0:
                min_temp = np.min(region_temps)
                mean_region_temp = np.mean(region_temps)
                
                anomaly = {
                    'type': 'coldspot',
                    'x': x,
                    'y': y,
                    'width': cw,
                    'height': ch,
                    'center_x': x + cw // 2,
                    'center_y': y + ch // 2,
                    'min_temperature': float(min_temp),
                    'mean_temperature': float(mean_region_temp),
                    'temperature_delta': float(mean_region_temp - mean_temp),
                    'area': float(area),
                    'severity': self._calculate_anomaly_severity(mean_region_temp, mean_temp),
                    'contour': contour
                }
                
                anomalies.append(anomaly)
                
        return sorted(anomalies, key=lambda a: abs(a['temperature_delta']), reverse=True)
        
    def _calculate_anomaly_severity(
        self,
        region_temp: float,
        baseline_temp: float
    ) -> int:
        delta = abs(region_temp - baseline_temp)
        
        if delta < 5.0:
            return 1
        elif delta < 10.0:
            return 2
        else:
            return 3
            
    def _semantic_segmentation(
        self,
        visible_image: np.ndarray,
        temperature_map: np.ndarray
    ) -> List[Dict[str, Any]]:
        regions = []
        
        if len(visible_image.shape) == 3:
            hsv = cv2.cvtColor(visible_image, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(visible_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = visible_image.copy()
            hsv = cv2.cvtColor(visible_image, cv2.COLOR_GRAY2BGR)
            hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
            
        metal_mask = self._detect_metal_surfaces(gray)
        hot_surface_mask = temperature_map > np.mean(temperature_map) + 5.0
        
        combined_mask = metal_mask | hot_surface_mask.astype(np.uint8)
        
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:
                continue
                
            x, y, cw, ch = cv2.boundingRect(contour)
            
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], 0, 255, -1)
            
            region_gray = gray[mask > 0]
            region_temp = temperature_map[mask > 0]
            
            if len(region_temp) > 0:
                region_type = self._classify_region_type(region_gray, region_temp)
                
                region = {
                    'type': region_type,
                    'x': x,
                    'y': y,
                    'width': cw,
                    'height': ch,
                    'mean_temperature': float(np.mean(region_temp)),
                    'mean_intensity': float(np.mean(region_gray)),
                    'area': float(area),
                    'contour': contour
                }
                
                regions.append(region)
                
        return regions
        
    def _detect_metal_surfaces(self, gray: np.ndarray) -> np.ndarray:
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        
        gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        
        gradient_normalized = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
        
        _, metal_mask = cv2.threshold(gradient_normalized, 50, 255, cv2.THRESH_BINARY)
        
        return metal_mask.astype(np.uint8)
        
    def _classify_region_type(
        self,
        intensities: np.ndarray,
        temperatures: np.ndarray
    ) -> str:
        mean_temp = np.mean(temperatures)
        mean_intensity = np.mean(intensities)
        
        if mean_temp > 40.0:
            return 'hot_component'
        elif mean_temp > 30.0:
            return 'warm_component'
        elif mean_intensity > 180:
            return 'metal_surface'
        elif mean_intensity < 80:
            return 'dark_component'
        else:
            return 'surface'
            
    def _calculate_fusion_confidence(
        self,
        visible: np.ndarray,
        thermal: np.ndarray
    ) -> float:
        if len(visible.shape) == 3:
            visible_gray = cv2.cvtColor(visible, cv2.COLOR_BGR2GRAY)
        else:
            visible_gray = visible.copy()
            
        if len(thermal.shape) == 3:
            thermal_gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
        else:
            thermal_gray = thermal.copy()
            
        visible_laplacian = cv2.Laplacian(visible_gray, cv2.CV_64F).var()
        thermal_laplacian = cv2.Laplacian(thermal_gray, cv2.CV_64F).var()
        
        sharpness_score = min(1.0, (visible_laplacian + thermal_laplacian) / 1000.0)
        
        correlation = np.corrcoef(visible_gray.flatten(), thermal_gray.flatten())[0, 1]
        correlation_score = abs(correlation)
        
        confidence = 0.5 * sharpness_score + 0.5 * correlation_score
        
        return float(np.clip(confidence, 0.0, 1.0))
        
    def process_frame(
        self,
        visible_image: np.ndarray,
        thermal_image: Optional[np.ndarray] = None
    ) -> Tuple[FusionResult, MultimodalFrame]:
        if thermal_image is None and self.thermal_simulator:
            thermal_image, temperature_map = self.thermal_simulator.generate_thermal_from_visible(
                visible_image
            )
        else:
            temperature_map = None
            
        fusion_result = self.fuse_images(
            visible_image,
            thermal_image,
            temperature_map
        )
        
        multimodal_frame = MultimodalFrame(
            visible_image=visible_image.copy(),
            thermal_image=thermal_image.copy() if thermal_image is not None else np.array([]),
            temperature_map=temperature_map.copy() if temperature_map is not None else np.array([])
        )
        
        return fusion_result, multimodal_frame
        
    def add_simulated_hotspot(
        self,
        x: int,
        y: int,
        radius: int,
        temperature: float,
        duration: float = 5.0
    ):
        if self.thermal_simulator:
            self.thermal_simulator.add_hotspot(x, y, radius, temperature, duration)
            
    def reset(self):
        if self.thermal_simulator:
            self.thermal_simulator.reset()
        self._fusion_history.clear()
        self._homography_matrix = None
