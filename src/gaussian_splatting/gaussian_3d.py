import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time
import math


@dataclass
class Gaussian3D:
    gaussian_id: int = 0
    
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3) * 0.1)
    
    opacity: float = 1.0
    color: np.ndarray = field(default_factory=lambda: np.ones(3) * 0.5)
    
    semantic_label: int = 0
    material_type: int = 0
    
    base_temperature: float = 25.0
    current_temperature: float = 25.0
    
    thermal_expansion_coeff: float = 1.2e-5
    
    is_static: bool = False
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_scaling_matrix(self) -> np.ndarray:
        return np.diag(self.scale)
        
    def get_rotation_matrix(self) -> np.ndarray:
        w, x, y, z = self.rotation
        return np.array([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
            [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
            [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
        ])
        
    def get_covariance_matrix(self) -> np.ndarray:
        R = self.get_rotation_matrix()
        S = self.get_scaling_matrix()
        return R @ S @ S.T @ R.T
        
    def apply_thermal_expansion(self, temperature_change: float):
        if self.is_static:
            return
            
        expansion_factor = 1.0 + self.thermal_expansion_coeff * temperature_change
        
        self.scale *= expansion_factor
        
        displacement = self.position * self.thermal_expansion_coeff * temperature_change
        self.position += displacement
        
    def update_temperature(self, new_temperature: float):
        delta_t = new_temperature - self.current_temperature
        
        if abs(delta_t) > 0.1:
            self.apply_thermal_expansion(delta_t)
            
        self.current_temperature = new_temperature
        
    def compute_deformation_from_temperature(self) -> np.ndarray:
        delta_t = self.current_temperature - self.base_temperature
        return self.position * self.thermal_expansion_coeff * delta_t
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'gaussian_id': self.gaussian_id,
            'position': self.position.tolist(),
            'rotation': self.rotation.tolist(),
            'scale': self.scale.tolist(),
            'opacity': self.opacity,
            'color': self.color.tolist(),
            'semantic_label': self.semantic_label,
            'material_type': self.material_type,
            'base_temperature': self.base_temperature,
            'current_temperature': self.current_temperature,
            'thermal_expansion_coeff': self.thermal_expansion_coeff,
            'is_static': self.is_static
        }
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Gaussian3D':
        return cls(
            gaussian_id=data.get('gaussian_id', 0),
            position=np.array(data.get('position', [0, 0, 0])),
            rotation=np.array(data.get('rotation', [1, 0, 0, 0])),
            scale=np.array(data.get('scale', [0.1, 0.1, 0.1])),
            opacity=data.get('opacity', 1.0),
            color=np.array(data.get('color', [0.5, 0.5, 0.5])),
            semantic_label=data.get('semantic_label', 0),
            material_type=data.get('material_type', 0),
            base_temperature=data.get('base_temperature', 25.0),
            current_temperature=data.get('current_temperature', 25.0),
            thermal_expansion_coeff=data.get('thermal_expansion_coeff', 1.2e-5),
            is_static=data.get('is_static', False)
        )


@dataclass
class Gaussian4D(Gaussian3D):
    motion_params: np.ndarray = field(default_factory=lambda: np.zeros(6))
    
    motion_scale_factors: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1]))
    
    keyframe_positions: Dict[float, np.ndarray] = field(default_factory=dict)
    keyframe_rotations: Dict[float, np.ndarray] = field(default_factory=dict)
    keyframe_scales: Dict[float, np.ndarray] = field(default_factory=dict)
    keyframe_temperatures: Dict[float, float] = field(default_factory=dict)
    
    def get_position_at_time(self, timestamp: float) -> np.ndarray:
        if not self.keyframe_positions:
            return self.position.copy()
            
        timestamps = sorted(self.keyframe_positions.keys())
        
        if timestamp <= timestamps[0]:
            return self.keyframe_positions[timestamps[0]].copy()
            
        if timestamp >= timestamps[-1]:
            return self.keyframe_positions[timestamps[-1]].copy()
            
        for i in range(len(timestamps) - 1):
            t1, t2 = timestamps[i], timestamps[i + 1]
            if t1 <= timestamp <= t2:
                alpha = (timestamp - t1) / (t2 - t1)
                p1 = self.keyframe_positions[t1]
                p2 = self.keyframe_positions[t2]
                return p1 + alpha * (p2 - p1)
                
        return self.position.copy()
        
    def get_rotation_at_time(self, timestamp: float) -> np.ndarray:
        if not self.keyframe_rotations:
            return self.rotation.copy()
            
        timestamps = sorted(self.keyframe_rotations.keys())
        
        if timestamp <= timestamps[0]:
            return self.keyframe_rotations[timestamps[0]].copy()
            
        if timestamp >= timestamps[-1]:
            return self.keyframe_rotations[timestamps[-1]].copy()
            
        for i in range(len(timestamps) - 1):
            t1, t2 = timestamps[i], timestamps[i + 1]
            if t1 <= timestamp <= t2:
                alpha = (timestamp - t1) / (t2 - t1)
                q1 = self.keyframe_rotations[t1]
                q2 = self.keyframe_rotations[t2]
                return self._slerp_quaternion(q1, q2, alpha)
                
        return self.rotation.copy()
        
    def get_scale_at_time(self, timestamp: float) -> np.ndarray:
        if not self.keyframe_scales:
            return self.scale.copy()
            
        timestamps = sorted(self.keyframe_scales.keys())
        
        if timestamp <= timestamps[0]:
            return self.keyframe_scales[timestamps[0]].copy()
            
        if timestamp >= timestamps[-1]:
            return self.keyframe_scales[timestamps[-1]].copy()
            
        for i in range(len(timestamps) - 1):
            t1, t2 = timestamps[i], timestamps[i + 1]
            if t1 <= timestamp <= t2:
                alpha = (timestamp - t1) / (t2 - t1)
                s1 = self.keyframe_scales[t1]
                s2 = self.keyframe_scales[t2]
                return s1 + alpha * (s2 - s1)
                
        return self.scale.copy()
        
    def get_temperature_at_time(self, timestamp: float) -> float:
        if not self.keyframe_temperatures:
            return self.current_temperature
            
        timestamps = sorted(self.keyframe_temperatures.keys())
        
        if timestamp <= timestamps[0]:
            return self.keyframe_temperatures[timestamps[0]]
            
        if timestamp >= timestamps[-1]:
            return self.keyframe_temperatures[timestamps[-1]]
            
        for i in range(len(timestamps) - 1):
            t1, t2 = timestamps[i], timestamps[i + 1]
            if t1 <= timestamp <= t2:
                alpha = (timestamp - t1) / (t2 - t1)
                temp1 = self.keyframe_temperatures[t1]
                temp2 = self.keyframe_temperatures[t2]
                return temp1 + alpha * (temp2 - temp1)
                
        return self.current_temperature
        
    def _slerp_quaternion(
        self,
        q1: np.ndarray,
        q2: np.ndarray,
        alpha: float
    ) -> np.ndarray:
        dot = np.dot(q1, q2)
        
        if dot < 0.0:
            q2 = -q2
            dot = -dot
            
        if dot > 0.9995:
            result = q1 + alpha * (q2 - q1)
            return result / np.linalg.norm(result)
            
        theta_0 = np.arccos(dot)
        theta = theta_0 * alpha
        
        q_perp = q2 - q1 * dot
        q_perp = q_perp / np.linalg.norm(q_perp)
        
        return q1 * np.cos(theta) + q_perp * np.sin(theta)
        
    def add_keyframe(
        self,
        timestamp: float,
        position: Optional[np.ndarray] = None,
        rotation: Optional[np.ndarray] = None,
        scale: Optional[np.ndarray] = None,
        temperature: Optional[float] = None
    ):
        if position is not None:
            self.keyframe_positions[timestamp] = position.copy()
            
        if rotation is not None:
            self.keyframe_rotations[timestamp] = rotation.copy()
            
        if scale is not None:
            self.keyframe_scales[timestamp] = scale.copy()
            
        if temperature is not None:
            self.keyframe_temperatures[timestamp] = temperature
            
    def apply_motion_update(self, dt: float):
        if self.is_static:
            return
            
        velocity = self.motion_params[:3] * self.motion_scale_factors[:3]
        angular_velocity = self.motion_params[3:] * self.motion_scale_factors[3:]
        
        self.position += velocity * dt
        
        if np.linalg.norm(angular_velocity) > 0:
            angle = np.linalg.norm(angular_velocity) * dt
            axis = angular_velocity / np.linalg.norm(angular_velocity)
            
            delta_q = self._axis_angle_to_quaternion(axis, angle)
            self.rotation = self._multiply_quaternions(delta_q, self.rotation)
            
    def _axis_angle_to_quaternion(self, axis: np.ndarray, angle: float) -> np.ndarray:
        half_angle = angle * 0.5
        s = np.sin(half_angle)
        return np.array([
            np.cos(half_angle),
            axis[0] * s,
            axis[1] * s,
            axis[2] * s
        ])
        
    def _multiply_quaternions(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        ])
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'motion_params': self.motion_params.tolist(),
            'motion_scale_factors': self.motion_scale_factors.tolist(),
            'keyframe_count': len(self.keyframe_positions)
        })
        return base


class GaussianScene:
    SEMANTIC_LABELS = {
        0: 'background',
        1: 'equipment',
        2: 'component',
        3: 'pipeline',
        4: 'hotspot',
        5: 'sensor',
        6: 'hand',
        7: 'tool'
    }
    
    MATERIAL_TYPES = {
        0: 'unknown',
        1: 'steel',
        2: 'aluminum',
        3: 'copper',
        4: 'plastic',
        5: 'rubber',
        6: 'ceramic',
        7: 'glass'
    }
    
    THERMAL_COEFFICIENTS = {
        0: 1e-5,
        1: 1.2e-5,
        2: 2.3e-5,
        3: 1.7e-5,
        4: 7e-5,
        5: 2e-4,
        6: 3e-6,
        7: 9e-6
    }

    def __init__(self):
        self._gaussians: Dict[int, Gaussian4D] = {}
        self._next_gaussian_id = 1
        
        self._start_time = time.time()
        self._last_update_time = time.time()
        
        self._temperature_field: Dict[Tuple[int, int, int], float] = {}
        self._voxel_size = 0.05
        
        self._scene_bounds_min = np.array([-5.0, -5.0, -5.0])
        self._scene_bounds_max = np.array([5.0, 5.0, 5.0])
        
    def create_gaussian(
        self,
        position: np.ndarray,
        scale: np.ndarray = None,
        color: np.ndarray = None,
        semantic_label: int = 0,
        material_type: int = 0,
        base_temperature: float = 25.0,
        is_static: bool = False
    ) -> Gaussian4D:
        gaussian = Gaussian4D(
            gaussian_id=self._next_gaussian_id,
            position=position.copy(),
            scale=scale.copy() if scale is not None else np.array([0.1, 0.1, 0.1]),
            color=color.copy() if color is not None else np.array([0.5, 0.5, 0.5]),
            semantic_label=semantic_label,
            material_type=material_type,
            base_temperature=base_temperature,
            current_temperature=base_temperature,
            thermal_expansion_coeff=self.THERMAL_COEFFICIENTS.get(material_type, 1e-5),
            is_static=is_static
        )
        
        self._gaussians[self._next_gaussian_id] = gaussian
        self._next_gaussian_id += 1
        
        return gaussian
        
    def get_gaussian(self, gaussian_id: int) -> Optional[Gaussian4D]:
        return self._gaussians.get(gaussian_id)
        
    def get_all_gaussians(self) -> List[Gaussian4D]:
        return list(self._gaussians.values())
        
    def get_gaussians_by_semantic(self, semantic_label: int) -> List[Gaussian4D]:
        return [
            g for g in self._gaussians.values()
            if g.semantic_label == semantic_label
        ]
        
    def update_temperature_field(
        self,
        heat_sources: List[Dict[str, Any]]
    ):
        for heat_source in heat_sources:
            center = heat_source.get('center', np.zeros(3))
            radius = heat_source.get('radius', 0.5)
            temperature = heat_source.get('temperature', 50.0)
            
            for dx in np.arange(-radius, radius, self._voxel_size):
                for dy in np.arange(-radius, radius, self._voxel_size):
                    for dz in np.arange(-radius, radius, self._voxel_size):
                        point = center + np.array([dx, dy, dz])
                        dist = np.linalg.norm(np.array([dx, dy, dz]))
                        
                        if dist <= radius:
                            voxel_key = self._point_to_voxel_key(point)
                            falloff = 1.0 - (dist / radius) ** 2
                            new_temp = 25.0 + (temperature - 25.0) * falloff
                            
                            current_temp = self._temperature_field.get(voxel_key, 25.0)
                            self._temperature_field[voxel_key] = (
                                current_temp * 0.8 + new_temp * 0.2
                            )
                            
    def _point_to_voxel_key(self, point: np.ndarray) -> Tuple[int, int, int]:
        grid_coord = np.floor(
            (point - self._scene_bounds_min) / self._voxel_size
        ).astype(np.int32)
        return (int(grid_coord[0]), int(grid_coord[1]), int(grid_coord[2]))
        
    def get_temperature_at(self, point: np.ndarray) -> float:
        voxel_key = self._point_to_voxel_key(point)
        return self._temperature_field.get(voxel_key, 25.0)
        
    def update_scene(self, dt: float = None):
        current_time = time.time()
        
        if dt is None:
            dt = current_time - self._last_update_time
            
        self._last_update_time = current_time
        
        for gaussian in self._gaussians.values():
            local_temp = self.get_temperature_at(gaussian.position)
            gaussian.update_temperature(local_temp)
            
            gaussian.apply_motion_update(dt)
            
    def create_equipment_model(
        self,
        center_position: np.ndarray,
        equipment_type: str = "pump",
        scale: float = 1.0
    ) -> List[Gaussian4D]:
        gaussians = []
        
        if equipment_type == "pump":
            main_body = self.create_gaussian(
                position=center_position,
                scale=np.array([0.4, 0.3, 0.4]) * scale,
                color=np.array([0.3, 0.3, 0.35]),
                semantic_label=1,
                material_type=1,
                base_temperature=25.0,
                is_static=True
            )
            gaussians.append(main_body)
            
            motor_position = center_position + np.array([0.35, 0.0, 0.0]) * scale
            motor = self.create_gaussian(
                position=motor_position,
                scale=np.array([0.3, 0.25, 0.25]) * scale,
                color=np.array([0.2, 0.2, 0.25]),
                semantic_label=2,
                material_type=1,
                base_temperature=30.0,
                is_static=False
            )
            motor.motion_params[3] = 2.0
            gaussians.append(motor)
            
            impeller_position = center_position + np.array([0.0, 0.0, 0.2]) * scale
            impeller = self.create_gaussian(
                position=impeller_position,
                scale=np.array([0.15, 0.15, 0.08]) * scale,
                color=np.array([0.4, 0.35, 0.3]),
                semantic_label=2,
                material_type=3,
                base_temperature=35.0,
                is_static=False
            )
            impeller.motion_params[5] = 5.0
            gaussians.append(impeller)
            
            bearing_positions = [
                center_position + np.array([0.15, 0.0, 0.0]) * scale,
                center_position + np.array([-0.15, 0.0, 0.0]) * scale
            ]
            
            for i, pos in enumerate(bearing_positions):
                bearing = self.create_gaussian(
                    position=pos,
                    scale=np.array([0.08, 0.08, 0.06]) * scale,
                    color=np.array([0.5, 0.5, 0.55]),
                    semantic_label=2,
                    material_type=1,
                    base_temperature=28.0,
                    is_static=False
                )
                gaussians.append(bearing)
                
        elif equipment_type == "motor":
            stator = self.create_gaussian(
                position=center_position,
                scale=np.array([0.5, 0.35, 0.35]) * scale,
                color=np.array([0.25, 0.25, 0.3]),
                semantic_label=1,
                material_type=1,
                base_temperature=35.0,
                is_static=True
            )
            gaussians.append(stator)
            
            rotor = self.create_gaussian(
                position=center_position,
                scale=np.array([0.25, 0.15, 0.15]) * scale,
                color=np.array([0.4, 0.3, 0.25]),
                semantic_label=2,
                material_type=3,
                base_temperature=40.0,
                is_static=False
            )
            rotor.motion_params[0] = 0.0
            rotor.motion_params[4] = 10.0
            gaussians.append(rotor)
            
        elif equipment_type == "valve":
            body = self.create_gaussian(
                position=center_position,
                scale=np.array([0.3, 0.2, 0.3]) * scale,
                color=np.array([0.35, 0.3, 0.25]),
                semantic_label=1,
                material_type=1,
                base_temperature=25.0,
                is_static=True
            )
            gaussians.append(body)
            
            handle = self.create_gaussian(
                position=center_position + np.array([0.0, 0.15, 0.0]) * scale,
                scale=np.array([0.02, 0.15, 0.05]) * scale,
                color=np.array([0.6, 0.2, 0.1]),
                semantic_label=2,
                material_type=1,
                base_temperature=25.0,
                is_static=False
            )
            gaussians.append(handle)
            
        return gaussians
        
    def detect_deformation(self) -> List[Dict[str, Any]]:
        deformations = []
        
        for gaussian in self._gaussians.values():
            if gaussian.is_static:
                continue
                
            current_scale = gaussian.scale
            initial_scale = np.array([0.1, 0.1, 0.1])
            
            scale_change = np.linalg.norm(current_scale - initial_scale) / np.linalg.norm(initial_scale)
            
            temp_change = gaussian.current_temperature - gaussian.base_temperature
            
            if scale_change > 0.001 or abs(temp_change) > 2.0:
                deformations.append({
                    'gaussian_id': gaussian.gaussian_id,
                    'semantic_label': gaussian.semantic_label,
                    'material_type': gaussian.material_type,
                    'position': gaussian.position.copy(),
                    'scale_change_percent': scale_change * 100,
                    'temperature_change': temp_change,
                    'current_temperature': gaussian.current_temperature,
                    'severity': self._calculate_deformation_severity(scale_change, temp_change)
                })
                
        return sorted(deformations, key=lambda d: d['severity'], reverse=True)
        
    def _calculate_deformation_severity(
        self,
        scale_change: float,
        temp_change: float
    ) -> int:
        score = 0
        
        if abs(scale_change) > 0.05:
            score += 2
        elif abs(scale_change) > 0.02:
            score += 1
            
        if abs(temp_change) > 15.0:
            score += 2
        elif abs(temp_change) > 8.0:
            score += 1
            
        return min(score, 3)
        
    def get_statistics(self) -> Dict[str, Any]:
        stats = {
            'total_gaussians': len(self._gaussians),
            'static_gaussians': sum(1 for g in self._gaussians.values() if g.is_static),
            'dynamic_gaussians': sum(1 for g in self._gaussians.values() if not g.is_static),
            'semantic_distribution': {},
            'temperature_voxels': len(self._temperature_field),
            'elapsed_time': time.time() - self._start_time
        }
        
        for label in self.SEMANTIC_LABELS:
            count = len(self.get_gaussians_by_semantic(label))
            if count > 0:
                stats['semantic_distribution'][self.SEMANTIC_LABELS[label]] = count
                
        return stats
        
    def clear(self):
        self._gaussians.clear()
        self._temperature_field.clear()
        self._next_gaussian_id = 1
        self._start_time = time.time()
        self._last_update_time = time.time()
