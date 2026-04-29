import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque


@dataclass
class FeaturePoint:
    id: int = 0
    x: float = 0.0
    y: float = 0.0
    descriptor: np.ndarray = field(default_factory=lambda: np.array([]))
    response: float = 0.0
    size: float = 0.0
    angle: float = 0.0
    octave: int = 0
    
    world_position: Optional[np.ndarray] = None
    track_id: int = -1
    frame_count: int = 0
    last_seen_frame: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'x': self.x,
            'y': self.y,
            'response': self.response,
            'size': self.size,
            'angle': self.angle,
            'octave': self.octave,
            'track_id': self.track_id,
            'frame_count': self.frame_count,
            'has_world_position': self.world_position is not None
        }


@dataclass
class FeatureMatch:
    query_idx: int = 0
    train_idx: int = 0
    distance: float = 0.0
    confidence: float = 0.0
    
    query_point: Optional[FeaturePoint] = None
    train_point: Optional[FeaturePoint] = None


class FeatureExtractor:
    DETECTOR_ORB = 'ORB'
    DETECTOR_SIFT = 'SIFT'
    DETECTOR_FAST = 'FAST'
    DETECTOR_GFTT = 'GFTT'
    
    def __init__(
        self,
        detector_type: str = 'ORB',
        max_features: int = 2000,
        scale_factor: float = 1.2,
        nlevels: int = 8,
        edge_threshold: int = 31,
        first_level: int = 0,
        WTA_K: int = 2,
        score_type: int = 0,
        patch_size: int = 31,
        fast_threshold: int = 20
    ):
        self.detector_type = detector_type
        self.max_features = max_features
        self.scale_factor = scale_factor
        self.nlevels = nlevels
        self.edge_threshold = edge_threshold
        self.first_level = first_level
        self.WTA_K = WTA_K
        self.score_type = score_type
        self.patch_size = patch_size
        self.fast_threshold = fast_threshold
        
        self._detector = None
        self._matcher = None
        self._next_point_id = 0
        self._next_track_id = 0
        
        self._initialize_detector()
        self._initialize_matcher()
        
    def _initialize_detector(self):
        if self.detector_type == self.DETECTOR_ORB:
            try:
                self._detector = cv2.ORB_create(
                    nfeatures=self.max_features,
                    scaleFactor=self.scale_factor,
                    nlevels=self.nlevels,
                    edgeThreshold=self.edge_threshold,
                    firstLevel=self.first_level,
                    WTA_K=self.WTA_K,
                    scoreType=cv2.ORB_HARRIS_SCORE if self.score_type == 0 else cv2.ORB_FAST_SCORE,
                    patchSize=self.patch_size,
                    fastThreshold=self.fast_threshold
                )
            except Exception as e:
                print(f"ORB创建失败: {e}, 使用备用方案")
                self._detector = cv2.FastFeatureDetector_create(threshold=self.fast_threshold)
                self.detector_type = self.DETECTOR_FAST
                
        elif self.detector_type == self.DETECTOR_SIFT:
            try:
                self._detector = cv2.SIFT_create(nfeatures=self.max_features)
            except Exception as e:
                print(f"SIFT创建失败: {e}, 使用ORB")
                self._detector = cv2.ORB_create(nfeatures=self.max_features)
                self.detector_type = self.DETECTOR_ORB
                
        elif self.detector_type == self.DETECTOR_FAST:
            self._detector = cv2.FastFeatureDetector_create(threshold=self.fast_threshold)
            
        elif self.detector_type == self.DETECTOR_GFTT:
            self._detector = cv2.GFTTDetector_create(
                maxCorners=self.max_features,
                qualityLevel=0.01,
                minDistance=10
            )
        else:
            self._detector = cv2.ORB_create(nfeatures=self.max_features)
            self.detector_type = self.DETECTOR_ORB
            
    def _initialize_matcher(self):
        if self.detector_type in [self.DETECTOR_ORB, self.DETECTOR_FAST, self.DETECTOR_GFTT]:
            self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            self._matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            
    def detect_and_compute(
        self,
        frame: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[List[FeaturePoint], np.ndarray]:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
            
        if self.detector_type in [self.DETECTOR_ORB, self.DETECTOR_SIFT]:
            try:
                keypoints, descriptors = self._detector.detectAndCompute(gray, mask)
            except Exception:
                keypoints = self._detector.detect(gray, mask)
                descriptors = None
        else:
            keypoints = self._detector.detect(gray, mask)
            descriptors = None
            
        if descriptors is None:
            descriptors = np.array([])
            
        feature_points = []
        for i, kp in enumerate(keypoints):
            point = FeaturePoint(
                id=self._next_point_id,
                x=kp.pt[0],
                y=kp.pt[1],
                descriptor=descriptors[i] if len(descriptors) > i else np.array([]),
                response=kp.response,
                size=kp.size,
                angle=kp.angle,
                octave=kp.octave
            )
            feature_points.append(point)
            self._next_point_id += 1
            
        return feature_points, descriptors
        
    def detect(
        self,
        frame: np.ndarray,
        mask: Optional[np.ndarray] = None
    ) -> List[FeaturePoint]:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
            
        keypoints = self._detector.detect(gray, mask)
        
        feature_points = []
        for kp in keypoints:
            point = FeaturePoint(
                id=self._next_point_id,
                x=kp.pt[0],
                y=kp.pt[1],
                response=kp.response,
                size=kp.size,
                angle=kp.angle,
                octave=kp.octave
            )
            feature_points.append(point)
            self._next_point_id += 1
            
        return feature_points
        
    def compute(
        self,
        frame: np.ndarray,
        keypoints: List[FeaturePoint]
    ) -> Tuple[List[FeaturePoint], np.ndarray]:
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
            
        cv_kp = [cv2.KeyPoint(kp.x, kp.y, kp.size, kp.angle, kp.response, kp.octave) for kp in keypoints]
        
        try:
            cv_kp, descriptors = self._detector.compute(gray, cv_kp)
        except Exception:
            descriptors = None
            
        if descriptors is None or len(descriptors) == 0:
            return keypoints, np.array([])
            
        for i, (kp, desc) in enumerate(zip(cv_kp, descriptors)):
            if i < len(keypoints):
                keypoints[i].descriptor = desc
                
        return keypoints, descriptors
        
    def match(
        self,
        descriptors1: np.ndarray,
        descriptors2: np.ndarray,
        k: int = 2,
        ratio_threshold: float = 0.75
    ) -> List[FeatureMatch]:
        if len(descriptors1) == 0 or len(descriptors2) == 0:
            return []
            
        try:
            if k == 1:
                matches = self._matcher.match(descriptors1, descriptors2)
                good_matches = [
                    FeatureMatch(
                        query_idx=m.queryIdx,
                        train_idx=m.trainIdx,
                        distance=m.distance,
                        confidence=1.0 - m.distance / 100.0
                    )
                    for m in matches
                ]
            else:
                matches = self._matcher.knnMatch(descriptors1, descriptors2, k=k)
                good_matches = []
                
                for match_pair in matches:
                    if len(match_pair) >= 2:
                        m1, m2 = match_pair
                        if m1.distance < ratio_threshold * m2.distance:
                            confidence = 1.0 - (m1.distance / m2.distance) if m2.distance > 0 else 0.0
                            good_matches.append(FeatureMatch(
                                query_idx=m1.queryIdx,
                                train_idx=m1.trainIdx,
                                distance=m1.distance,
                                confidence=confidence
                            ))
                            
            good_matches.sort(key=lambda x: x.distance)
            
            return good_matches
            
        except Exception as e:
            print(f"特征匹配错误: {e}")
            return []
            
    def draw_keypoints(
        self,
        frame: np.ndarray,
        points: List[FeaturePoint],
        color: Tuple[int, int, int] = (0, 255, 0),
        flags: int = 0
    ) -> np.ndarray:
        display = frame.copy()
        
        cv_kp = [
            cv2.KeyPoint(p.x, p.y, p.size, p.angle, p.response, p.octave)
            for p in points
        ]
        
        display = cv2.drawKeypoints(
            display,
            cv_kp,
            None,
            color=color,
            flags=flags
        )
        
        return display
        
    def draw_matches(
        self,
        frame1: np.ndarray,
        points1: List[FeaturePoint],
        frame2: np.ndarray,
        points2: List[FeaturePoint],
        matches: List[FeatureMatch],
        match_color: Tuple[int, int, int] = (0, 255, 0),
        single_point_color: Tuple[int, int, int] = (255, 0, 0),
        flags: int = 0
    ) -> np.ndarray:
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]
        
        display = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        display[:h1, :w1] = frame1
        display[:h2, w1:w1 + w2] = frame2
        
        for match in matches:
            if match.query_idx < len(points1) and match.train_idx < len(points2):
                p1 = points1[match.query_idx]
                p2 = points2[match.train_idx]
                
                pt1 = (int(p1.x), int(p1.y))
                pt2 = (int(p2.x + w1), int(p2.y))
                
                alpha = match.confidence
                color = tuple(int(c * alpha + 100 * (1 - alpha)) for c in match_color)
                
                cv2.line(display, pt1, pt2, color, 1)
                cv2.circle(display, pt1, 3, single_point_color, -1)
                cv2.circle(display, pt2, 3, single_point_color, -1)
                
        return display
        
    def reset_id_counters(self):
        self._next_point_id = 0
        self._next_track_id = 0
        
    def get_next_track_id(self) -> int:
        track_id = self._next_track_id
        self._next_track_id += 1
        return track_id
