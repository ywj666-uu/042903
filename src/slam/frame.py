import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque

from .feature_extractor import FeaturePoint


@dataclass
class CameraIntrinsics:
    fx: float = 500.0
    fy: float = 500.0
    cx: float = 320.0
    cy: float = 240.0
    width: int = 640
    height: int = 480
    
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    
    @property
    def matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'fx': self.fx,
            'fy': self.fy,
            'cx': self.cx,
            'cy': self.cy,
            'width': self.width,
            'height': self.height
        }


@dataclass
class SE3Pose:
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    
    def __post_init__(self):
        if isinstance(self.rotation, list):
            self.rotation = np.array(self.rotation, dtype=np.float64)
        if isinstance(self.translation, list):
            self.translation = np.array(self.translation, dtype=np.float64)
            
    @property
    def matrix(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rotation
        T[:3, 3] = self.translation
        return T
        
    @property
    def inverse(self) -> 'SE3Pose':
        R_inv = self.rotation.T
        t_inv = -R_inv @ self.translation
        return SE3Pose(rotation=R_inv, translation=t_inv)
        
    def transform_point(self, point: np.ndarray) -> np.ndarray:
        if len(point) == 3:
            return self.rotation @ point + self.translation
        elif len(point) == 4:
            return self.matrix @ point
        return point
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'rotation': self.rotation.tolist(),
            'translation': self.translation.tolist()
        }
        
    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> 'SE3Pose':
        return cls(
            rotation=matrix[:3, :3].copy(),
            translation=matrix[:3, 3].copy()
        )
        
    @classmethod
    def identity(cls) -> 'SE3Pose':
        return cls(
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64)
        )


@dataclass
class Frame:
    frame_id: int = 0
    timestamp: float = 0.0
    
    image: Optional[np.ndarray] = None
    gray_image: Optional[np.ndarray] = None
    
    features: List[FeaturePoint] = field(default_factory=list)
    descriptors: np.ndarray = field(default_factory=lambda: np.array([]))
    
    pose: SE3Pose = field(default_factory=SE3Pose.identity)
    
    is_keyframe: bool = False
    keyframe_id: int = -1
    
    matches_to_prev: List[Tuple[int, int]] = field(default_factory=list)
    
    tracked_points: Dict[int, int] = field(default_factory=dict)
    
    _lock: Any = None
    
    def __post_init__(self):
        if self.image is not None:
            if len(self.image.shape) == 3:
                self.gray_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            else:
                self.gray_image = self.image.copy()
                
    def get_feature_by_track_id(self, track_id: int) -> Optional[FeaturePoint]:
        for feat in self.features:
            if feat.track_id == track_id:
                return feat
        return None
        
    def get_keypoints_array(self) -> np.ndarray:
        if not self.features:
            return np.array([])
        return np.array([[f.x, f.y] for f in self.features], dtype=np.float32)
        
    def get_3d_points(self) -> Dict[int, np.ndarray]:
        points = {}
        for feat in self.features:
            if feat.world_position is not None:
                points[feat.track_id] = feat.world_position.copy()
        return points
        
    def draw_features(
        self,
        color: Tuple[int, int, int] = (0, 255, 0),
        draw_ids: bool = False
    ) -> np.ndarray:
        if self.image is None:
            return np.array([])
            
        display = self.image.copy()
        
        for feat in self.features:
            pt = (int(feat.x), int(feat.y))
            
            if feat.world_position is not None:
                cv2.circle(display, pt, 5, (0, 255, 255), 2)
            else:
                cv2.circle(display, pt, 3, color, 1)
                
            if draw_ids and feat.track_id >= 0:
                cv2.putText(
                    display,
                    str(feat.track_id),
                    (int(feat.x) + 5, int(feat.y) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )
                
        return display
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'frame_id': self.frame_id,
            'timestamp': self.timestamp,
            'feature_count': len(self.features),
            'is_keyframe': self.is_keyframe,
            'keyframe_id': self.keyframe_id,
            'pose': self.pose.to_dict()
        }


@dataclass
class MapPoint:
    map_point_id: int = 0
    
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    normal: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    
    descriptor: np.ndarray = field(default_factory=lambda: np.array([]))
    
    observed_frames: List[Tuple[int, int]] = field(default_factory=list)
    
    min_distance: float = 0.0
    max_distance: float = 100.0
    
    num_observations: int = 0
    found_count: int = 0
    visible_count: int = 0
    
    is_bad: bool = False
    
    def __post_init__(self):
        if isinstance(self.position, list):
            self.position = np.array(self.position, dtype=np.float64)
        if isinstance(self.normal, list):
            self.normal = np.array(self.normal, dtype=np.float64)
            
    def add_observation(self, frame_id: int, feature_idx: int):
        self.observed_frames.append((frame_id, feature_idx))
        self.num_observations += 1
        
    def get_observation_count(self) -> int:
        return self.num_observations
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'map_point_id': self.map_point_id,
            'position': self.position.tolist(),
            'normal': self.normal.tolist(),
            'num_observations': self.num_observations,
            'is_bad': self.is_bad
        }


@dataclass
class Map:
    map_points: Dict[int, MapPoint] = field(default_factory=dict)
    keyframes: Dict[int, Frame] = field(default_factory=dict)
    
    _next_map_point_id: int = 0
    _next_keyframe_id: int = 0
    
    _lock: Any = None
    
    def get_next_map_point_id(self) -> int:
        mid = self._next_map_point_id
        self._next_map_point_id += 1
        return mid
        
    def get_next_keyframe_id(self) -> int:
        kid = self._next_keyframe_id
        self._next_keyframe_id += 1
        return kid
        
    def add_map_point(self, point: MapPoint) -> int:
        if point.map_point_id < 0:
            point.map_point_id = self.get_next_map_point_id()
        self.map_points[point.map_point_id] = point
        return point.map_point_id
        
    def add_keyframe(self, frame: Frame) -> int:
        if not frame.is_keyframe:
            frame.is_keyframe = True
        if frame.keyframe_id < 0:
            frame.keyframe_id = self.get_next_keyframe_id()
        self.keyframes[frame.keyframe_id] = frame
        return frame.keyframe_id
        
    def get_map_point(self, map_point_id: int) -> Optional[MapPoint]:
        return self.map_points.get(map_point_id)
        
    def get_keyframe(self, keyframe_id: int) -> Optional[Frame]:
        return self.keyframes.get(keyframe_id)
        
    def get_all_map_points(self) -> List[MapPoint]:
        return list(self.map_points.values())
        
    def get_all_keyframes(self) -> List[Frame]:
        return list(self.keyframes.values())
        
    def get_good_map_points(self, min_observations: int = 3) -> List[MapPoint]:
        return [
            p for p in self.map_points.values()
            if not p.is_bad and p.num_observations >= min_observations
        ]
        
    def get_recent_keyframes(self, count: int = 5) -> List[Frame]:
        keyframes = sorted(self.keyframes.values(), key=lambda f: f.frame_id, reverse=True)
        return keyframes[:count]
        
    def remove_bad_map_points(self):
        to_remove = []
        for mid, point in self.map_points.items():
            if point.is_bad or point.num_observations < 2:
                to_remove.append(mid)
        for mid in to_remove:
            del self.map_points[mid]
        return len(to_remove)
        
    def clear(self):
        self.map_points.clear()
        self.keyframes.clear()
        self._next_map_point_id = 0
        self._next_keyframe_id = 0
        
    def get_statistics(self) -> Dict[str, Any]:
        good_points = self.get_good_map_points()
        return {
            'total_map_points': len(self.map_points),
            'good_map_points': len(good_points),
            'total_keyframes': len(self.keyframes)
        }
