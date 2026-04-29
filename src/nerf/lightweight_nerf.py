import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time
import math


@dataclass
class Ray:
    origin: np.ndarray
    direction: np.ndarray
    min_t: float = 0.01
    max_t: float = 10.0
    
    def at(self, t: float) -> np.ndarray:
        return self.origin + t * self.direction


@dataclass
class NeRFSceneRepresentation:
    voxels: Dict[int, Dict] = field(default_factory=dict)
    
    hash_table: Dict[int, np.ndarray] = field(default_factory=dict)
    
    voxel_size: float = 0.05
    
    min_bound: np.ndarray = field(default_factory=lambda: np.array([-5.0, -5.0, -5.0]))
    max_bound: np.ndarray = field(default_factory=lambda: np.array([5.0, 5.0, 5.0]))
    
    resolution: Tuple[int, int, int] = (100, 100, 100)


@dataclass
class NeRFRaySample:
    position: np.ndarray
    density: float
    color: np.ndarray
    semantic_label: int
    temperature: float
    material_type: int


class HashGridEncoder:
    NUM_TABLES = 16
    MAX_TABLE_SIZE = 2 ** 16
    
    def __init__(
        self,
        min_resolution: int = 16,
        max_resolution: int = 512,
        feature_dim: int = 2
    ):
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.feature_dim = feature_dim
        
        self.b = np.exp(
            (np.log(max_resolution) - np.log(min_resolution)) / (self.NUM_TABLES - 1)
        )
        
        self.tables: List[Dict[int, np.ndarray]] = []
        
        for i in range(self.NUM_TABLES):
            resolution = int(min_resolution * (self.b ** i))
            table_size = min(resolution ** 3, self.MAX_TABLE_SIZE)
            
            self.tables.append({})
            
        self._random_offsets = np.random.randint(
            low=0,
            high=2 ** 31,
            size=(self.NUM_TABLES, 3),
            dtype=np.int64
        )
        
    def _hash(self, x: int, y: int, z: int, table_idx: int) -> int:
        primes = [1, 2654435761, 805459861]
        
        h = 0
        for idx, coord in enumerate([x, y, z]):
            h ^= (coord ^ self._random_offsets[table_idx, idx]) * primes[idx]
            
        return h % self.MAX_TABLE_SIZE
        
    def encode(self, position: np.ndarray, bounds: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        min_bound, max_bound = bounds
        
        normalized = (position - min_bound) / (max_bound - min_bound)
        normalized = np.clip(normalized, 0.0, 1.0)
        
        features = []
        
        for i in range(self.NUM_TABLES):
            resolution = int(self.min_resolution * (self.b ** i))
            
            pos_scaled = normalized * (resolution - 1)
            pos_floor = np.floor(pos_scaled).astype(np.int32)
            pos_frac = pos_scaled - pos_floor
            
            corners = []
            for dx in [0, 1]:
                for dy in [0, 1]:
                    for dz in [0, 1]:
                        corner_idx = pos_floor + np.array([dx, dy, dz])
                        corner_idx = np.clip(corner_idx, 0, resolution - 1)
                        corners.append(corner_idx)
                        
            corner_features = []
            for corner in corners:
                hash_idx = self._hash(corner[0], corner[1], corner[2], i)
                
                if hash_idx not in self.tables[i]:
                    self.tables[i][hash_idx] = np.random.randn(self.feature_dim).astype(np.float32) * 0.01
                    
                corner_features.append(self.tables[i][hash_idx])
                
            corner_features = np.array(corner_features)
            
            weights = []
            for dx in [0, 1]:
                for dy in [0, 1]:
                    for dz in [0, 1]:
                        w = (dx * pos_frac[0] + (1 - dx) * (1 - pos_frac[0]))
                        w *= (dy * pos_frac[1] + (1 - dy) * (1 - pos_frac[1]))
                        w *= (dz * pos_frac[2] + (1 - dz) * (1 - pos_frac[2]))
                        weights.append(w)
                        
            weights = np.array(weights)
            
            interpolated = np.sum(corner_features * weights[:, np.newaxis], axis=0)
            features.append(interpolated)
            
        return np.concatenate(features)
        
    def get_dimensionality(self) -> int:
        return self.NUM_TABLES * self.feature_dim


class TinyMLP:
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        use_positional_encoding: bool = False,
        positional_encoding_levels: int = 4
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.use_positional_encoding = use_positional_encoding
        self.positional_encoding_levels = positional_encoding_levels
        
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        
        prev_dim = input_dim
        if use_positional_encoding:
            prev_dim = input_dim * (2 * positional_encoding_levels + 1)
            
        for hidden_dim in hidden_dims:
            self.weights.append(
                np.random.randn(prev_dim, hidden_dim).astype(np.float32) * np.sqrt(2.0 / prev_dim)
            )
            self.biases.append(
                np.zeros(hidden_dim, dtype=np.float32)
            )
            prev_dim = hidden_dim
            
        self.weights.append(
            np.random.randn(prev_dim, output_dim).astype(np.float32) * 0.01
        )
        self.biases.append(
            np.zeros(output_dim, dtype=np.float32)
        )
        
    def _positional_encoding(self, x: np.ndarray) -> np.ndarray:
        if not self.use_positional_encoding:
            return x
            
        encoded = [x]
        for level in range(self.positional_encoding_levels):
            freq = 2.0 ** level
            encoded.append(np.sin(freq * np.pi * x))
            encoded.append(np.cos(freq * np.pi * x))
            
        return np.concatenate(encoded)
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self._positional_encoding(x)
        
        for i in range(len(self.weights) - 1):
            h = h @ self.weights[i] + self.biases[i]
            h = np.maximum(h, 0.0)
            
        output = h @ self.weights[-1] + self.biases[-1]
        
        return output
        
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)


class LightweightNeRF:
    DENSITY_MODEL_OUTPUT = 1
    COLOR_MODEL_OUTPUT = 3
    SEMANTIC_MODEL_OUTPUT = 5
    PROPERTY_MODEL_OUTPUT = 2

    def __init__(
        self,
        min_bound: np.ndarray = None,
        max_bound: np.ndarray = None,
        voxel_size: float = 0.05
    ):
        self.min_bound = min_bound if min_bound is not None else np.array([-5.0, -5.0, -5.0])
        self.max_bound = max_bound if max_bound is not None else np.array([5.0, 5.0, 5.0])
        self.voxel_size = voxel_size
        
        self.hash_encoder = HashGridEncoder(
            min_resolution=16,
            max_resolution=512,
            feature_dim=2
        )
        
        encoder_dim = self.hash_encoder.get_dimensionality()
        
        self.density_network = TinyMLP(
            input_dim=encoder_dim + 3,
            hidden_dims=[64, 32],
            output_dim=self.DENSITY_MODEL_OUTPUT
        )
        
        self.color_network = TinyMLP(
            input_dim=encoder_dim + 3,
            hidden_dims=[64, 32],
            output_dim=self.COLOR_MODEL_OUTPUT
        )
        
        self.semantic_network = TinyMLP(
            input_dim=encoder_dim + 3,
            hidden_dims=[64, 32],
            output_dim=self.SEMANTIC_MODEL_OUTPUT
        )
        
        self.property_network = TinyMLP(
            input_dim=encoder_dim + 3,
            hidden_dims=[64, 32],
            output_dim=self.PROPERTY_MODEL_OUTPUT
        )
        
        self._initialized = False
        self._training_samples: List[Dict[str, Any]] = []
        self._max_training_samples = 1000
        
        self.scene_representation = NeRFSceneRepresentation(
            voxel_size=voxel_size,
            min_bound=self.min_bound.copy(),
            max_bound=self.max_bound.copy()
        )
        
        self._semantic_labels = {
            0: 'background',
            1: 'equipment',
            2: 'component',
            3: 'pipeline',
            4: 'surface'
        }
        
        self._material_types = {
            0: 'unknown',
            1: 'metal',
            2: 'plastic',
            3: 'rubber',
            4: 'glass',
            5: 'ceramic'
        }
        
    def _position_to_voxel_key(self, position: np.ndarray) -> int:
        voxel_coord = np.floor((position - self.min_bound) / self.voxel_size).astype(np.int32)
        
        key = (
            voxel_coord[0] * 1000000 +
            voxel_coord[1] * 1000 +
            voxel_coord[2]
        )
        
        return int(key)
        
    def is_position_in_bounds(self, position: np.ndarray) -> bool:
        return np.all(position >= self.min_bound) and np.all(position <= self.max_bound)
        
    def query_density(self, position: np.ndarray) -> float:
        if not self.is_position_in_bounds(position):
            return 0.0
            
        encoded = self.hash_encoder.encode(position, (self.min_bound, self.max_bound))
        
        network_input = np.concatenate([encoded, position])
        
        density_raw = self.density_network.predict(network_input)
        
        density = np.maximum(0.0, density_raw[0])
        
        voxel_key = self._position_to_voxel_key(position)
        if voxel_key in self.scene_representation.voxels:
            cached_density = self.scene_representation.voxels[voxel_key].get('density')
            if cached_density is not None:
                density = 0.7 * density + 0.3 * cached_density
                
        return density
        
    def query_color(self, position: np.ndarray, view_direction: np.ndarray = None) -> np.ndarray:
        if not self.is_position_in_bounds(position):
            return np.array([0.5, 0.5, 0.5])
            
        encoded = self.hash_encoder.encode(position, (self.min_bound, self.max_bound))
        
        view_dir = view_direction if view_direction is not None else np.array([0.0, 0.0, 1.0])
        network_input = np.concatenate([encoded, view_dir])
        
        color_raw = self.color_network.predict(network_input)
        
        color = np.clip(color_raw, 0.0, 1.0)
        
        return color
        
    def query_semantic(self, position: np.ndarray) -> Tuple[int, np.ndarray]:
        if not self.is_position_in_bounds(position):
            return 0, np.zeros(self.SEMANTIC_MODEL_OUTPUT)
            
        encoded = self.hash_encoder.encode(position, (self.min_bound, self.max_bound))
        network_input = np.concatenate([encoded, position])
        
        logits = self.semantic_network.predict(network_input)
        
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        semantic_label = int(np.argmax(probs))
        
        return semantic_label, probs
        
    def query_properties(self, position: np.ndarray) -> Dict[str, float]:
        if not self.is_position_in_bounds(position):
            return {
                'temperature': 25.0,
                'material_type': 0
            }
            
        encoded = self.hash_encoder.encode(position, (self.min_bound, self.max_bound))
        network_input = np.concatenate([encoded, position])
        
        properties_raw = self.property_network.predict(network_input)
        
        temperature = 20.0 + properties_raw[0] * 60.0
        
        material_raw = properties_raw[1]
        material_type = int(np.clip(np.floor(material_raw * len(self._material_types)), 0, len(self._material_types) - 1))
        
        return {
            'temperature': float(temperature),
            'material_type': material_type
        }
        
    def query_full(self, position: np.ndarray, view_direction: np.ndarray = None) -> NeRFRaySample:
        density = self.query_density(position)
        color = self.query_color(position, view_direction)
        semantic_label, _ = self.query_semantic(position)
        properties = self.query_properties(position)
        
        return NeRFRaySample(
            position=position.copy(),
            density=density,
            color=color,
            semantic_label=semantic_label,
            temperature=properties['temperature'],
            material_type=properties['material_type']
        )
        
    def sample_ray(
        self,
        ray: Ray,
        num_samples: int = 64,
        use_importance_sampling: bool = True
    ) -> Tuple[List[NeRFRaySample], np.ndarray]:
        samples = []
        
        depths = np.linspace(ray.min_t, ray.max_t, num_samples)
        
        deltas = depths[1:] - depths[:-1]
        deltas = np.append(deltas, deltas[-1])
        
        midpoints = depths + deltas / 2
        
        for t, mid_t, delta in zip(depths, midpoints, deltas):
            position = ray.at(mid_t)
            sample = self.query_full(position, ray.direction)
            samples.append(sample)
            
        return samples, deltas
        
    def render_ray(
        self,
        ray: Ray,
        num_samples: int = 64
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        samples, deltas = self.sample_ray(ray, num_samples)
        
        colors = np.array([s.color for s in samples])
        densities = np.array([s.density for s in samples])
        
        alphas = 1.0 - np.exp(-densities * deltas)
        
        transmittance = np.cumprod(np.append(1.0, 1.0 - alphas + 1e-10))[:-1]
        
        weights = alphas * transmittance
        
        final_color = np.sum(colors * weights[:, np.newaxis], axis=0)
        
        depth = np.sum(np.array([ray.at(t)[2] for t, _ in enumerate(samples)]) * weights)
        
        accumulated_density = np.sum(densities * deltas)
        
        semantic_labels = np.array([s.semantic_label for s in samples])
        temperatures = np.array([s.temperature for s in samples])
        
        if np.sum(weights) > 1e-6:
            dominant_semantic = int(np.bincount(semantic_labels, weights=weights).argmax())
            avg_temperature = float(np.sum(temperatures * weights) / np.sum(weights))
        else:
            dominant_semantic = 0
            avg_temperature = 25.0
            
        metadata = {
            'accumulated_density': float(accumulated_density),
            'semantic_label': dominant_semantic,
            'temperature': avg_temperature,
            'weights': weights,
            'samples': samples
        }
        
        return final_color, depth, metadata
        
    def add_training_sample(
        self,
        position: np.ndarray,
        color: np.ndarray,
        density: float = None,
        semantic_label: int = None,
        temperature: float = None
    ):
        if len(self._training_samples) >= self._max_training_samples:
            self._training_samples.pop(0)
            
        sample = {
            'position': position.copy(),
            'color': color.copy(),
            'density': density if density is not None else 1.0,
            'semantic_label': semantic_label if semantic_label is not None else 0,
            'temperature': temperature if temperature is not None else 25.0
        }
        
        self._training_samples.append(sample)
        
        voxel_key = self._position_to_voxel_key(position)
        if voxel_key not in self.scene_representation.voxels:
            self.scene_representation.voxels[voxel_key] = {}
            
        voxel = self.scene_representation.voxels[voxel_key]
        voxel['density'] = voxel.get('density', 0.0) * 0.9 + density * 0.1 if density else voxel.get('density', 1.0)
        voxel['semantic'] = semantic_label if semantic_label else voxel.get('semantic', 0)
        voxel['temperature'] = temperature if temperature else voxel.get('temperature', 25.0)
        
    def update_from_multi_view(
        self,
        images: List[np.ndarray],
        poses: List[np.ndarray],
        intrinsics: np.ndarray
    ):
        if len(images) < 2:
            return
            
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        
        for img_idx, (image, pose) in enumerate(zip(images, poses)):
            h, w = image.shape[:2]
            
            num_samples = min(100, h * w // 100)
            
            for _ in range(num_samples):
                u = np.random.randint(0, w)
                v = np.random.randint(0, h)
                
                x = (u - cx) / fx
                y = (v - cy) / fy
                
                direction = np.array([x, y, 1.0])
                direction = direction / np.linalg.norm(direction)
                
                R = pose[:3, :3]
                t = pose[:3, 3]
                
                direction_world = R @ direction
                origin_world = t
                
                for depth in np.linspace(0.5, 5.0, 5):
                    position = origin_world + direction_world * depth
                    
                    if self.is_position_in_bounds(position):
                        color = image[v, u].astype(np.float32) / 255.0
                        
                        self.add_training_sample(
                            position=position,
                            color=color,
                            density=1.0,
                            semantic_label=1
                        )
                        
    def get_scene_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.min_bound.copy(), self.max_bound.copy()
        
    def get_semantic_label_name(self, label: int) -> str:
        return self._semantic_labels.get(label, 'unknown')
        
    def get_material_type_name(self, material_type: int) -> str:
        return self._material_types.get(material_type, 'unknown')
        
    def estimate_surface_deformation(
        self,
        position: np.ndarray,
        temperature_change: float
    ) -> np.ndarray:
        properties = self.query_properties(position)
        material_type = properties['material_type']
        
        thermal_expansion_coefficients = {
            0: 1e-5,
            1: 1.2e-5,
            2: 5e-5,
            3: 2e-4,
            4: 9e-6,
            5: 3e-6
        }
        
        alpha = thermal_expansion_coefficients.get(material_type, 1e-5)
        
        delta = position * alpha * temperature_change
        
        return delta
        
    def get_voxel_count(self) -> int:
        return len(self.scene_representation.voxels)
        
    def clear(self):
        self.scene_representation.voxels.clear()
        self._training_samples.clear()
        self._initialized = False


class DynamicNeRFScene:
    def __init__(
        self,
        min_bound: np.ndarray = None,
        max_bound: np.ndarray = None
    ):
        self.nerf = LightweightNeRF(min_bound, max_bound)
        
        self._dynamic_objects: Dict[str, Dict[str, Any]] = {}
        
        self._temperature_field: Dict[Tuple[int, int, int], float] = {}
        
        self._deformation_field: Dict[Tuple[int, int, int], np.ndarray] = {}
        
        self._last_update_time = time.time()
        
    def add_dynamic_object(
        self,
        object_id: str,
        center_position: np.ndarray,
        size: np.ndarray,
        semantic_label: int = 1,
        base_temperature: float = 25.0
    ):
        self._dynamic_objects[object_id] = {
            'center': center_position.copy(),
            'size': size.copy(),
            'semantic_label': semantic_label,
            'base_temperature': base_temperature,
            'current_temperature': base_temperature,
            'deformation': np.zeros(3),
            'velocity': np.zeros(3)
        }
        
    def update_temperature_field(
        self,
        heat_sources: List[Dict[str, Any]]
    ):
        for heat_source in heat_sources:
            center = heat_source.get('center', np.zeros(3))
            radius = heat_source.get('radius', 0.5)
            temperature = heat_source.get('temperature', 50.0)
            
            min_bound, max_bound = self.nerf.get_scene_bounds()
            voxel_size = self.nerf.voxel_size
            
            for dx in np.arange(-radius, radius, voxel_size):
                for dy in np.arange(-radius, radius, voxel_size):
                    for dz in np.arange(-radius, radius, voxel_size):
                        point = center + np.array([dx, dy, dz])
                        dist = np.linalg.norm(np.array([dx, dy, dz]))
                        
                        if dist <= radius:
                            voxel_key = (
                                int((point[0] - min_bound[0]) / voxel_size),
                                int((point[1] - min_bound[1]) / voxel_size),
                                int((point[2] - min_bound[2]) / voxel_size)
                            )
                            
                            falloff = 1.0 - (dist / radius) ** 2
                            current_temp = self._temperature_field.get(voxel_key, 25.0)
                            new_temp = 25.0 + (temperature - 25.0) * falloff
                            
                            self._temperature_field[voxel_key] = (
                                current_temp * 0.8 + new_temp * 0.2
                            )
                            
    def update_deformation(self):
        min_bound, max_bound = self.nerf.get_scene_bounds()
        voxel_size = self.nerf.voxel_size
        
        for voxel_key, temp in self._temperature_field.items():
            temp_change = temp - 25.0
            
            position = min_bound + np.array([
                voxel_key[0] * voxel_size + voxel_size / 2,
                voxel_key[1] * voxel_size + voxel_size / 2,
                voxel_key[2] * voxel_size + voxel_size / 2
            ])
            
            deformation = self.nerf.estimate_surface_deformation(position, temp_change)
            self._deformation_field[voxel_key] = deformation
            
    def query_with_deformation(
        self,
        original_position: np.ndarray,
        view_direction: np.ndarray = None
    ) -> NeRFRaySample:
        min_bound, max_bound = self.nerf.get_scene_bounds()
        voxel_size = self.nerf.voxel_size
        
        voxel_key = (
            int((original_position[0] - min_bound[0]) / voxel_size),
            int((original_position[1] - min_bound[1]) / voxel_size),
            int((original_position[2] - min_bound[2]) / voxel_size)
        )
        
        deformation = self._deformation_field.get(voxel_key, np.zeros(3))
        deformed_position = original_position + deformation
        
        sample = self.nerf.query_full(deformed_position, view_direction)
        
        temperature = self._temperature_field.get(voxel_key, 25.0)
        sample.temperature = temperature
        
        return sample
        
    def get_temperature_at(self, position: np.ndarray) -> float:
        min_bound, max_bound = self.nerf.get_scene_bounds()
        voxel_size = self.nerf.voxel_size
        
        voxel_key = (
            int((position[0] - min_bound[0]) / voxel_size),
            int((position[1] - min_bound[1]) / voxel_size),
            int((position[2] - min_bound[2]) / voxel_size)
        )
        
        return self._temperature_field.get(voxel_key, 25.0)
        
    def get_deformation_at(self, position: np.ndarray) -> np.ndarray:
        min_bound, max_bound = self.nerf.get_scene_bounds()
        voxel_size = self.nerf.voxel_size
        
        voxel_key = (
            int((position[0] - min_bound[0]) / voxel_size),
            int((position[1] - min_bound[1]) / voxel_size),
            int((position[2] - min_bound[2]) / voxel_size)
        )
        
        return self._deformation_field.get(voxel_key, np.zeros(3))
        
    def update(self):
        current_time = time.time()
        dt = current_time - self._last_update_time
        self._last_update_time = current_time
        
        self.update_deformation()
        
    def clear(self):
        self.nerf.clear()
        self._dynamic_objects.clear()
        self._temperature_field.clear()
        self._deformation_field.clear()
