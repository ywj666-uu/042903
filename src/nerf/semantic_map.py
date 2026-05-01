import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque, defaultdict
import time
import math

from .lightweight_nerf import (
    LightweightNeRF,
    DynamicNeRFScene,
    NeRFRaySample,
    Ray
)


@dataclass
class SemanticVoxel:
    voxel_id: int = 0
    
    min_bound: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    max_bound: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    center: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5]))
    
    density: float = 0.0
    
    color: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5]))
    
    semantic_label: int = 0
    semantic_confidence: float = 0.0
    
    temperature: float = 25.0
    temperature_variance: float = 0.0
    
    material_type: int = 0
    
    deformation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    deformation_rate: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    observation_count: int = 0
    last_observed_time: float = 0.0
    
    is_dynamic: bool = False
    is_occupied: bool = False
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_size(self) -> np.ndarray:
        return self.max_bound - self.min_bound
        
    def get_volume(self) -> float:
        size = self.get_size()
        return size[0] * size[1] * size[2]
        
    def contains_point(self, point: np.ndarray) -> bool:
        return np.all(point >= self.min_bound) and np.all(point <= self.max_bound)
        
    def update_temperature(self, new_temp: float, timestamp: float = None):
        if timestamp is None:
            timestamp = time.time()
            
        self.observation_count += 1
        
        old_mean = self.temperature
        old_count = self.observation_count - 1
        
        self.temperature = (old_mean * old_count + new_temp) / (old_count + 1)
        
        if old_count > 0:
            old_var = self.temperature_variance
            delta = new_temp - old_mean
            self.temperature_variance = (
                (old_var * old_count + delta * (new_temp - self.temperature)) / 
                (old_count + 1)
            )
            
        self.last_observed_time = timestamp
        self.is_dynamic = self.temperature_variance > 1.0
        
    def update_deformation(self, new_deformation: np.ndarray, dt: float = 0.033):
        if dt > 0:
            self.deformation_rate = (new_deformation - self.deformation) / dt
        self.deformation = new_deformation.copy()
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'voxel_id': self.voxel_id,
            'min_bound': self.min_bound.tolist(),
            'max_bound': self.max_bound.tolist(),
            'center': self.center.tolist(),
            'density': self.density,
            'color': self.color.tolist(),
            'semantic_label': self.semantic_label,
            'semantic_confidence': self.semantic_confidence,
            'temperature': self.temperature,
            'temperature_variance': self.temperature_variance,
            'material_type': self.material_type,
            'deformation': self.deformation.tolist(),
            'deformation_rate': self.deformation_rate.tolist(),
            'observation_count': self.observation_count,
            'last_observed_time': self.last_observed_time,
            'is_dynamic': self.is_dynamic,
            'is_occupied': self.is_occupied
        }


@dataclass
class SemanticObject:
    object_id: str = ""
    
    semantic_class: str = ""
    semantic_id: int = 0
    
    min_bound: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    max_bound: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    center: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5]))
    
    voxel_ids: List[int] = field(default_factory=list)
    
    avg_temperature: float = 25.0
    max_temperature: float = 25.0
    min_temperature: float = 25.0
    
    avg_deformation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    max_deformation_magnitude: float = 0.0
    
    confidence: float = 0.0
    
    metadata: Dict[str, Any] = field(default_factory=dict)


class DynamicSemanticMap:
    SEMANTIC_LABELS = {
        0: 'background',
        1: 'equipment',
        2: 'component',
        3: 'pipeline',
        4: 'surface',
        5: 'hotspot',
        6: 'fault_region',
        7: 'tool',
        8: 'hand'
    }
    
    MATERIAL_TYPES = {
        0: 'unknown',
        1: 'metal',
        2: 'plastic',
        3: 'rubber',
        4: 'glass',
        5: 'ceramic',
        6: 'composite'
    }

    def __init__(
        self,
        min_bound: np.ndarray = None,
        max_bound: np.ndarray = None,
        voxel_size: float = 0.05
    ):
        self.min_bound = min_bound if min_bound is not None else np.array([-5.0, -5.0, -5.0])
        self.max_bound = max_bound if max_bound is not None else np.array([5.0, 5.0, 5.0])
        self.voxel_size = voxel_size
        
        grid_dims = ((self.max_bound - self.min_bound) / self.voxel_size).astype(np.int32)
        self.grid_width, self.grid_height, self.grid_depth = grid_dims
        
        self._voxels: Dict[int, SemanticVoxel] = {}
        
        self._semantic_objects: Dict[str, SemanticObject] = {}
        
        self._nerf_scene = DynamicNeRFScene(min_bound, max_bound)
        
        self._last_update_time = time.time()
        
        self._update_history: deque = deque(maxlen=100)
        
    def _point_to_voxel_key(self, point: np.ndarray) -> int:
        grid_coord = np.floor((point - self.min_bound) / self.voxel_size).astype(np.int32)
        grid_coord = np.clip(
            grid_coord,
            0,
            np.array([self.grid_width - 1, self.grid_height - 1, self.grid_depth - 1])
        )
        
        key = (
            grid_coord[0] * self.grid_height * self.grid_depth +
            grid_coord[1] * self.grid_depth +
            grid_coord[2]
        )
        
        return int(key)
        
    def _key_to_grid_coord(self, key: int) -> Tuple[int, int, int]:
        z = key % self.grid_depth
        y = (key // self.grid_depth) % self.grid_height
        x = key // (self.grid_height * self.grid_depth)
        
        return int(x), int(y), int(z)
        
    def _create_voxel(self, key: int, grid_coord: Tuple[int, int, int]) -> SemanticVoxel:
        x, y, z = grid_coord
        
        min_bound = self.min_bound + np.array([x, y, z]) * self.voxel_size
        max_bound = min_bound + np.array([self.voxel_size, self.voxel_size, self.voxel_size])
        center = (min_bound + max_bound) / 2
        
        voxel = SemanticVoxel(
            voxel_id=key,
            min_bound=min_bound,
            max_bound=max_bound,
            center=center
        )
        
        self._voxels[key] = voxel
        
        return voxel
        
    def get_or_create_voxel(self, point: np.ndarray) -> SemanticVoxel:
        key = self._point_to_voxel_key(point)
        
        if key in self._voxels:
            return self._voxels[key]
            
        grid_coord = self._key_to_grid_coord(key)
        return self._create_voxel(key, grid_coord)
        
    def get_voxel(self, point: np.ndarray) -> Optional[SemanticVoxel]:
        key = self._point_to_voxel_key(point)
        return self._voxels.get(key)
        
    def update_voxel_from_nerf(self, point: np.ndarray):
        sample = self._nerf_scene.query_with_deformation(point)
        
        voxel = self.get_or_create_voxel(point)
        
        voxel.density = sample.density
        
        if sample.density > 0.5:
            voxel.is_occupied = True
            
            voxel.color = sample.color.copy()
            voxel.semantic_label = sample.semantic_label
            voxel.material_type = sample.material_type
            voxel.temperature = sample.temperature
            voxel.semantic_confidence = 0.8
            
        return voxel
        
    def update_from_ray(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        num_samples: int = 64
    ):
        ray = Ray(origin, direction)
        
        samples, _ = self._nerf_scene.nerf.sample_ray(ray, num_samples)
        
        for sample in samples:
            if sample.density > 0.1:
                self.update_voxel_from_nerf(sample.position)
                
    def update_temperature_field(
        self,
        heat_sources: List[Dict[str, Any]]
    ):
        self._nerf_scene.update_temperature_field(heat_sources)
        
        for heat_source in heat_sources:
            center = heat_source.get('center', np.zeros(3))
            radius = heat_source.get('radius', 0.5)
            temperature = heat_source.get('temperature', 50.0)
            
            for dx in np.arange(-radius, radius, self.voxel_size):
                for dy in np.arange(-radius, radius, self.voxel_size):
                    for dz in np.arange(-radius, radius, self.voxel_size):
                        point = center + np.array([dx, dy, dz])
                        dist = np.linalg.norm(np.array([dx, dy, dz]))
                        
                        if dist <= radius:
                            voxel = self.get_or_create_voxel(point)
                            
                            falloff = 1.0 - (dist / radius) ** 2
                            new_temp = 25.0 + (temperature - 25.0) * falloff
                            
                            voxel.update_temperature(new_temp)
                            
    def update_deformations(self):
        self._nerf_scene.update()
        
        for voxel in self._voxels.values():
            deformation = self._nerf_scene.get_deformation_at(voxel.center)
            
            current_time = time.time()
            dt = current_time - self._last_update_time
            
            voxel.update_deformation(deformation, dt)
            
        self._last_update_time = time.time()
        
    def query_voxel(self, point: np.ndarray) -> Optional[SemanticVoxel]:
        return self.get_voxel(point)
        
    def query_semantic_at(self, point: np.ndarray) -> Tuple[int, float]:
        voxel = self.get_voxel(point)
        
        if voxel and voxel.is_occupied:
            return voxel.semantic_label, voxel.semantic_confidence
            
        return 0, 0.0
        
    def query_temperature_at(self, point: np.ndarray) -> float:
        voxel = self.get_voxel(point)
        
        if voxel and voxel.observation_count > 0:
            return voxel.temperature
            
        return self._nerf_scene.get_temperature_at(point)
        
    def query_deformation_at(self, point: np.ndarray) -> np.ndarray:
        voxel = self.get_voxel(point)
        
        if voxel:
            return voxel.deformation.copy()
            
        return self._nerf_scene.get_deformation_at(point)
        
    def get_semantic_objects(self, semantic_label: Optional[int] = None) -> List[SemanticObject]:
        if semantic_label is None:
            return list(self._semantic_objects.values())
            
        return [
            obj for obj in self._semantic_objects.values()
            if obj.semantic_id == semantic_label
        ]
        
    def get_semantic_label_name(self, label: int) -> str:
        return self.SEMANTIC_LABELS.get(label, 'unknown')
        
    def get_material_type_name(self, material_type: int) -> str:
        return self.MATERIAL_TYPES.get(material_type, 'unknown')
        
    def find_hot_voxels(
        self,
        min_temperature: float = 40.0,
        min_observation_count: int = 3
    ) -> List[SemanticVoxel]:
        hot_voxels = []
        
        for voxel in self._voxels.values():
            if (voxel.temperature > min_temperature and 
                voxel.observation_count >= min_observation_count):
                hot_voxels.append(voxel)
                
        return sorted(hot_voxels, key=lambda v: v.temperature, reverse=True)
        
    def find_dynamic_voxels(self) -> List[SemanticVoxel]:
        dynamic_voxels = []
        
        for voxel in self._voxels.values():
            if voxel.is_dynamic or np.linalg.norm(voxel.deformation_rate) > 0.001:
                dynamic_voxels.append(voxel)
                
        return dynamic_voxels
        
    def find_fault_regions(
        self,
        temp_threshold: float = 45.0,
        deformation_threshold: float = 0.005
    ) -> List[Dict[str, Any]]:
        fault_regions = []
        
        hot_voxels = self.find_hot_voxels(min_temperature=temp_threshold)
        dynamic_voxels = self.find_dynamic_voxels()
        
        all_fault_voxels = set(hot_voxels + dynamic_voxels)
        
        visited = set()
        
        for voxel in all_fault_voxels:
            if voxel.voxel_id in visited:
                continue
                
            region_voxels = self._grow_region(voxel, visited, all_fault_voxels)
            
            if len(region_voxels) >= 3:
                region_info = self._aggregate_region(region_voxels)
                fault_regions.append(region_info)
                
        return sorted(fault_regions, key=lambda r: r.get('severity', 0), reverse=True)
        
    def _grow_region(
        self,
        start_voxel: SemanticVoxel,
        visited: set,
        candidate_voxels: set
    ) -> List[SemanticVoxel]:
        region = []
        queue = [start_voxel]
        
        while queue:
            voxel = queue.pop()
            
            if voxel.voxel_id in visited:
                continue
                
            visited.add(voxel.voxel_id)
            region.append(voxel)
            
            neighbors = self._get_neighbor_voxels(voxel)
            
            for neighbor in neighbors:
                if neighbor in candidate_voxels and neighbor.voxel_id not in visited:
                    queue.append(neighbor)
                    
        return region
        
    def _get_neighbor_voxels(self, voxel: SemanticVoxel) -> List[SemanticVoxel]:
        neighbors = []
        grid_coord = self._key_to_grid_coord(voxel.voxel_id)
        x, y, z = grid_coord
        
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                        
                    nx, ny, nz = x + dx, y + dy, z + dz
                    
                    if (0 <= nx < self.grid_width and
                        0 <= ny < self.grid_height and
                        0 <= nz < self.grid_depth):
                        neighbor_key = (
                            nx * self.grid_height * self.grid_depth +
                            ny * self.grid_depth +
                            nz
                        )
                        
                        if neighbor_key in self._voxels:
                            neighbors.append(self._voxels[neighbor_key])
                            
        return neighbors
        
    def _aggregate_region(self, voxels: List[SemanticVoxel]) -> Dict[str, Any]:
        if not voxels:
            return {}
            
        centers = np.array([v.center for v in voxels])
        temps = np.array([v.temperature for v in voxels])
        deformations = np.array([v.deformation for v in voxels])
        
        min_bound = np.min(centers, axis=0) - self.voxel_size / 2
        max_bound = np.max(centers, axis=0) + self.voxel_size / 2
        center = np.mean(centers, axis=0)
        
        avg_temp = np.mean(temps)
        max_temp = np.max(temps)
        
        avg_deformation = np.mean(deformations, axis=0)
        max_deformation_mag = np.max(np.linalg.norm(deformations, axis=1))
        
        severity = 1
        if max_temp > 50.0 or max_deformation_mag > 0.01:
            severity = 3
        elif max_temp > 40.0 or max_deformation_mag > 0.005:
            severity = 2
            
        semantic_counts = defaultdict(int)
        for voxel in voxels:
            semantic_counts[voxel.semantic_label] += 1
            
        dominant_semantic = max(semantic_counts.keys(), key=semantic_counts.get) if semantic_counts else 0
        
        return {
            'voxels': voxels,
            'voxel_count': len(voxels),
            'min_bound': min_bound,
            'max_bound': max_bound,
            'center': center,
            'size': max_bound - min_bound,
            'avg_temperature': float(avg_temp),
            'max_temperature': float(max_temp),
            'avg_deformation': avg_deformation,
            'max_deformation_magnitude': float(max_deformation_mag),
            'severity': severity,
            'dominant_semantic': dominant_semantic,
            'semantic_label_name': self.get_semantic_label_name(dominant_semantic)
        }
        
    def get_statistics(self) -> Dict[str, Any]:
        stats = {
            'total_voxels': len(self._voxels),
            'occupied_voxels': sum(1 for v in self._voxels.values() if v.is_occupied),
            'dynamic_voxels': sum(1 for v in self._voxels.values() if v.is_dynamic),
            'semantic_objects': len(self._semantic_objects),
            'grid_dimensions': (self.grid_width, self.grid_height, self.grid_depth),
            'voxel_size': self.voxel_size
        }
        
        if self._voxels:
            temps = [v.temperature for v in self._voxels.values() if v.observation_count > 0]
            if temps:
                stats['avg_temperature'] = float(np.mean(temps))
                stats['max_temperature'] = float(np.max(temps))
                
        return stats
        
    def update(self):
        current_time = time.time()
        dt = current_time - self._last_update_time
        
        self.update_deformations()
        
        self._update_history.append({
            'timestamp': current_time,
            'dt': dt,
            'voxel_count': len(self._voxels)
        })
        
    def clear(self):
        self._voxels.clear()
        self._semantic_objects.clear()
        self._nerf_scene.clear()
        self._update_history.clear()
