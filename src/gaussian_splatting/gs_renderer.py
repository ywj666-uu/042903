import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time
import math

from .gaussian_3d import (
    Gaussian3D,
    Gaussian4D,
    GaussianScene
)


@dataclass
class RenderingSettings:
    image_width: int = 640
    image_height: int = 480
    
    fx: float = 500.0
    fy: float = 500.0
    
    near_plane: float = 0.1
    far_plane: float = 20.0
    
    show_deformation: bool = True
    show_temperature: bool = True
    show_semantic_labels: bool = False
    
    deformation_scale: float = 100.0
    temperature_colormap: int = cv2.COLORMAP_JET
    
    min_temperature_vis: float = 20.0
    max_temperature_vis: float = 80.0


class GaussianSplattingRenderer:
    def __init__(self, settings: Optional[RenderingSettings] = None):
        self.settings = settings or RenderingSettings()
        
        self._depth_buffer: Optional[np.ndarray] = None
        self._color_buffer: Optional[np.ndarray] = None
        self._opacity_buffer: Optional[np.ndarray] = None
        
        self._initialize_buffers()
        
    def _initialize_buffers(self):
        h, w = self.settings.image_height, self.settings.image_width
        
        self._depth_buffer = np.full((h, w), self.settings.far_plane, dtype=np.float32)
        self._color_buffer = np.zeros((h, w, 3), dtype=np.float32)
        self._opacity_buffer = np.zeros((h, w), dtype=np.float32)
        
    def set_camera_intrinsics(
        self,
        fx: float,
        fy: float,
        cx: float = None,
        cy: float = None
    ):
        self.settings.fx = fx
        self.settings.fy = fy
        
        if cx is not None:
            self.settings.cx = cx if cx else self.settings.image_width / 2
        if cy is not None:
            self.settings.cy = cy if cy else self.settings.image_height / 2
            
    def set_resolution(self, width: int, height: int):
        self.settings.image_width = width
        self.settings.image_height = height
        self._initialize_buffers()
        
    def project_3d_to_2d(
        self,
        point_3d: np.ndarray,
        camera_pose: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int]], float]:
        R = camera_pose[:3, :3]
        t = camera_pose[:3, 3]
        
        point_cam = R @ point_3d + t
        
        if point_cam[2] < self.settings.near_plane or point_cam[2] > self.settings.far_plane:
            return None, point_cam[2]
            
        cx = getattr(self.settings, 'cx', self.settings.image_width / 2)
        cy = getattr(self.settings, 'cy', self.settings.image_height / 2)
        
        u = int(self.settings.fx * point_cam[0] / point_cam[2] + cx)
        v = int(self.settings.fy * point_cam[1] / point_cam[2] + cy)
        
        if 0 <= u < self.settings.image_width and 0 <= v < self.settings.image_height:
            return (u, v), point_cam[2]
            
        return None, point_cam[2]
        
    def compute_gaussian_projection(
        self,
        gaussian: Gaussian4D,
        camera_pose: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int]], float, float, np.ndarray]:
        position = gaussian.position
        scale = gaussian.scale
        rotation = gaussian.get_rotation_matrix()
        
        image_center, depth = self.project_3d_to_2d(position, camera_pose)
        
        if image_center is None:
            return None, depth, 0.0, np.zeros(2)
            
        proj_scale = self.settings.fx / depth
        image_scale = scale * proj_scale
        
        return image_center, depth, gaussian.opacity, image_scale
        
    def render_gaussian(
        self,
        gaussian: Gaussian4D,
        camera_pose: np.ndarray,
        background: np.ndarray
    ) -> np.ndarray:
        image_center, depth, opacity, image_scale = self.compute_gaussian_projection(
            gaussian, camera_pose
        )
        
        if image_center is None:
            return background.copy()
            
        result = background.copy()
        h, w = result.shape[:2]
        cx, cy = image_center
        
        temp_color = self._get_temperature_color(gaussian.current_temperature)
        
        base_color = gaussian.color
        if self.settings.show_temperature:
            color = 0.5 * base_color + 0.5 * temp_color
        else:
            color = base_color
            
        max_radius = int(max(image_scale[0], image_scale[1]) * 3)
        max_radius = max(max_radius, 5)
        
        y_min = max(0, cy - max_radius)
        y_max = min(h, cy + max_radius)
        x_min = max(0, cx - max_radius)
        x_max = min(w, cx + max_radius)
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dx = (x - cx) / max(max(image_scale[0], 1e-6), 1e-6)
                dy = (y - cy) / max(max(image_scale[1], 1e-6), 1e-6)
                
                dist_sq = dx * dx + dy * dy
                
                if dist_sq > 9.0:
                    continue
                    
                gaussian_weight = np.exp(-0.5 * dist_sq)
                final_opacity = opacity * gaussian_weight
                
                bg_pixel = result[y, x].astype(np.float32)
                result[y, x] = (bg_pixel * (1 - final_opacity) + 
                               color * 255.0 * final_opacity).astype(np.uint8)
                
        return result
        
    def _get_temperature_color(self, temperature: float) -> np.ndarray:
        normalized = ((temperature - self.settings.min_temperature_vis) / 
                     (self.settings.max_temperature_vis - self.settings.min_temperature_vis))
        normalized = np.clip(normalized, 0.0, 1.0)
        
        if normalized < 0.25:
            t = normalized / 0.25
            return np.array([0, 0, int(128 + t * 127)]) / 255.0
        elif normalized < 0.5:
            t = (normalized - 0.25) / 0.25
            return np.array([0, int(t * 255), 255]) / 255.0
        elif normalized < 0.75:
            t = (normalized - 0.5) / 0.25
            return np.array([0, 255, int(255 - t * 255)]) / 255.0
        else:
            t = (normalized - 0.75) / 0.25
            return np.array([int(t * 255), 255, 0]) / 255.0
            
    def render_scene(
        self,
        scene: GaussianScene,
        camera_pose: np.ndarray,
        background: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if background is None:
            result = np.zeros((self.settings.image_height, self.settings.image_width, 3), dtype=np.uint8)
        else:
            result = background.copy()
            
        gaussians = scene.get_all_gaussians()
        
        sorted_gaussians = []
        for g in gaussians:
            _, depth = self.project_3d_to_2d(g.position, camera_pose)
            sorted_gaussians.append((-depth, g))
            
        sorted_gaussians.sort(key=lambda x: x[0])
        
        for _, gaussian in sorted_gaussians:
            result = self.render_gaussian(gaussian, camera_pose, result)
            
        return result
        
    def render_deformation_overlay(
        self,
        scene: GaussianScene,
        camera_pose: np.ndarray,
        background: np.ndarray
    ) -> np.ndarray:
        result = background.copy()
        h, w = result.shape[:2]
        
        deformations = scene.detect_deformation()
        
        for def_info in deformations:
            gaussian = scene.get_gaussian(def_info['gaussian_id'])
            if gaussian is None:
                continue
                
            image_center, depth, _, _ = self.compute_gaussian_projection(
                gaussian, camera_pose
            )
            
            if image_center is None:
                continue
                
            cx, cy = image_center
            
            severity = def_info['severity']
            
            if severity == 3:
                color = (0, 0, 255)
            elif severity == 2:
                color = (0, 165, 255)
            elif severity == 1:
                color = (0, 255, 255)
            else:
                continue
                
            radius = 15 + severity * 5
            
            current_time = time.time()
            pulse_phase = (current_time * 2) % (2 * np.pi)
            pulse_radius = int(radius * (1.0 + 0.2 * np.sin(pulse_phase)))
            
            cv2.circle(result, (cx, cy), pulse_radius, color, 2)
            
            label = f"形变: {def_info['scale_change_percent']:.1f}%"
            cv2.putText(
                result,
                label,
                (cx + 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
            
            temp_label = f"ΔT: {def_info['temperature_change']:+.1f}°C"
            cv2.putText(
                result,
                temp_label,
                (cx + 10, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
            
        return result
        
    def render_temperature_legend(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        width: int = 20,
        height: int = 100
    ) -> np.ndarray:
        result = image.copy()
        
        gradient = np.linspace(0, 255, height).astype(np.uint8)
        gradient = gradient.reshape(-1, 1)
        gradient = np.tile(gradient, (1, width))
        
        colormap = cv2.applyColorMap(gradient, self.settings.temperature_colormap)
        
        y_min = y
        y_max = y + height
        x_min = x
        x_max = x + width
        
        if (y_max <= result.shape[0] and x_max <= result.shape[1] and
            y_min >= 0 and x_min >= 0):
            result[y_min:y_max, x_min:x_max] = colormap
            
        min_temp = self.settings.min_temperature_vis
        max_temp = self.settings.max_temperature_vis
        
        cv2.putText(
            result,
            f"{max_temp:.0f}°C",
            (x + width + 5, y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1
        )
        
        cv2.putText(
            result,
            f"{min_temp:.0f}°C",
            (x + width + 5, y + height - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1
        )
        
        return result
        
    def render_info_panel(
        self,
        image: np.ndarray,
        scene: GaussianScene,
        camera_pose: np.ndarray
    ) -> np.ndarray:
        result = image.copy()
        h, w = result.shape[:2]
        
        panel_width = 180
        panel_height = 120
        x = w - panel_width - 10
        y = 10
        
        cv2.rectangle(result, (x, y), (x + panel_width, y + panel_height), (0, 0, 0), -1)
        cv2.rectangle(result, (x, y), (x + panel_width, y + panel_height), (0, 150, 255), 1)
        
        stats = scene.get_statistics()
        
        cv2.putText(
            result,
            "【4D-GS 数字孪生】",
            (x + 5, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )
        
        cv2.putText(
            result,
            f"高斯数量: {stats['total_gaussians']}",
            (x + 5, y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )
        
        cv2.putText(
            result,
            f"动态高斯: {stats['dynamic_gaussians']}",
            (x + 5, y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )
        
        deformations = scene.detect_deformation()
        severe_count = sum(1 for d in deformations if d['severity'] >= 2)
        
        if severe_count > 0:
            deform_color = (0, 0, 255)
        else:
            deform_color = (0, 255, 0)
            
        cv2.putText(
            result,
            f"形变告警: {severe_count}",
            (x + 5, y + 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            deform_color,
            1
        )
        
        elapsed = stats['elapsed_time']
        cv2.putText(
            result,
            f"运行时间: {elapsed:.0f}s",
            (x + 5, y + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        return result


class DigitalTwin:
    def __init__(
        self,
        renderer: Optional[GaussianSplattingRenderer] = None
    ):
        self.scene = GaussianScene()
        self.renderer = renderer or GaussianSplattingRenderer()
        
        self._history_timestamps: List[float] = []
        self._max_history_frames = 100
        
        self._equipment_models: Dict[str, List[int]] = {}
        
        self._start_time = time.time()
        
    def create_twin_from_equipment(
        self,
        equipment_type: str,
        center_position: np.ndarray,
        scale: float = 1.0,
        equipment_id: str = "default"
    ) -> List[int]:
        gaussians = self.scene.create_equipment_model(
            center_position,
            equipment_type,
            scale
        )
        
        gaussian_ids = [g.gaussian_id for g in gaussians]
        self._equipment_models[equipment_id] = gaussian_ids
        
        return gaussian_ids
        
    def update_twin_state(
        self,
        heat_sources: Optional[List[Dict[str, Any]]] = None,
        sensor_readings: Optional[Dict[str, float]] = None
    ):
        if heat_sources:
            self.scene.update_temperature_field(heat_sources)
            
        dt = 1.0 / 30.0
        self.scene.update_scene(dt)
        
        self._history_timestamps.append(time.time())
        if len(self._history_timestamps) > self._max_history_frames:
            self._history_timestamps.pop(0)
            
    def get_deformation_report(self) -> Dict[str, Any]:
        deformations = self.scene.detect_deformation()
        
        report = {
            'timestamp': time.time(),
            'elapsed_time': time.time() - self._start_time,
            'total_deformations': len(deformations),
            'by_severity': {
                'critical': sum(1 for d in deformations if d['severity'] == 3),
                'warning': sum(1 for d in deformations if d['severity'] == 2),
                'minor': sum(1 for d in deformations if d['severity'] == 1)
            },
            'details': deformations
        }
        
        return report
        
    def render(
        self,
        camera_pose: np.ndarray,
        background: Optional[np.ndarray] = None,
        show_overlay: bool = True
    ) -> np.ndarray:
        result = self.renderer.render_scene(
            self.scene,
            camera_pose,
            background
        )
        
        if show_overlay:
            result = self.renderer.render_deformation_overlay(
                self.scene,
                camera_pose,
                result
            )
            
            result = self.renderer.render_info_panel(
                result,
                self.scene,
                camera_pose
            )
            
            h, w = result.shape[:2]
            result = self.renderer.render_temperature_legend(
                result,
                10,
                h - 120
            )
            
        return result
        
    def get_statistics(self) -> Dict[str, Any]:
        stats = self.scene.get_statistics()
        stats.update({
            'equipment_count': len(self._equipment_models),
            'history_frames': len(self._history_timestamps)
        })
        return stats
        
    def reset(self):
        self.scene.clear()
        self._equipment_models.clear()
        self._history_timestamps.clear()
        self._start_time = time.time()
