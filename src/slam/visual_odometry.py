import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque

from .feature_extractor import FeatureExtractor, FeaturePoint, FeatureMatch
from .frame import Frame, SE3Pose, CameraIntrinsics, Map, MapPoint


@dataclass
class VOState:
    is_initialized: bool = False
    
    current_frame: Optional[Frame] = None
    previous_frame: Optional[Frame] = None
    reference_keyframe: Optional[Frame] = None
    
    relative_pose: SE3Pose = field(default_factory=SE3Pose.identity)
    absolute_pose: SE3Pose = field(default_factory=SE3Pose.identity)
    
    tracked_points: int = 0
    inlier_points: int = 0
    
    num_frames_processed: int = 0
    num_keyframes_created: int = 0
    
    tracking_quality: float = 1.0


class VisualOdometry:
    RANSAC_THRESHOLD = 1.0
    RANSAC_ITERATIONS = 1000
    
    MIN_INLIER_RATIO = 0.3
    MIN_TRACKED_POINTS = 50
    
    KEYFRAME_MIN_TRACKED = 80
    KEYFRAME_MAX_TRANSLATION = 0.5
    KEYFRAME_MAX_ROTATION = 0.5
    
    def __init__(
        self,
        camera_intrinsics: Optional[CameraIntrinsics] = None,
        feature_extractor: Optional[FeatureExtractor] = None
    ):
        self.camera_intrinsics = camera_intrinsics if camera_intrinsics else CameraIntrinsics()
        self.feature_extractor = feature_extractor if feature_extractor else FeatureExtractor()
        
        self.state = VOState()
        
        self._frame_buffer: deque = deque(maxlen=10)
        self._pose_history: deque = deque(maxlen=100)
        
        self._next_frame_id = 0
        
    def initialize(
        self,
        initial_frame: np.ndarray,
        timestamp: float = 0.0
    ) -> bool:
        if self.state.is_initialized:
            return True
            
        frame = Frame(
            frame_id=self._get_next_frame_id(),
            timestamp=timestamp,
            image=initial_frame.copy()
        )
        
        features, descriptors = self.feature_extractor.detect_and_compute(frame.image)
        frame.features = features
        frame.descriptors = descriptors
        
        self.state.current_frame = frame
        self.state.previous_frame = frame
        self.state.reference_keyframe = frame
        
        self.state.is_initialized = True
        self.state.num_frames_processed = 1
        
        self._frame_buffer.append(frame)
        self._pose_history.append(frame.pose.to_dict())
        
        print(f"视觉里程计初始化完成，检测到 {len(features)} 个特征点")
        return True
        
    def process_frame(
        self,
        frame_image: np.ndarray,
        timestamp: float = 0.0
    ) -> bool:
        if not self.state.is_initialized:
            return self.initialize(frame_image, timestamp)
            
        current_frame = Frame(
            frame_id=self._get_next_frame_id(),
            timestamp=timestamp,
            image=frame_image.copy()
        )
        
        features, descriptors = self.feature_extractor.detect_and_compute(current_frame.image)
        current_frame.features = features
        current_frame.descriptors = descriptors
        
        success = self._track_previous_frame(current_frame)
        
        if success:
            success = self._estimate_motion(current_frame)
            
        if success:
            self._update_state(current_frame)
            
            if self._should_create_keyframe():
                self._create_keyframe(current_frame)
                
            return True
        else:
            print("跟踪丢失，尝试重新初始化...")
            self._reset_tracking(current_frame)
            return False
            
    def _track_previous_frame(self, current_frame: Frame) -> bool:
        if self.state.previous_frame is None:
            return False
            
        prev_descriptors = self.state.previous_frame.descriptors
        curr_descriptors = current_frame.descriptors
        
        if len(prev_descriptors) == 0 or len(curr_descriptors) == 0:
            return False
            
        matches = self.feature_extractor.match(
            prev_descriptors,
            curr_descriptors,
            k=2,
            ratio_threshold=0.75
        )
        
        if len(matches) < 8:
            return False
            
        current_frame.matches_to_prev = [
            (m.query_idx, m.train_idx) for m in matches
        ]
        
        self.state.tracked_points = len(matches)
        
        return True
        
    def _estimate_motion(self, current_frame: Frame) -> bool:
        if self.state.previous_frame is None:
            return False
            
        if not current_frame.matches_to_prev:
            return False
            
        prev_pts = []
        curr_pts = []
        prev_3d = []
        
        has_3d_points = False
        
        for prev_idx, curr_idx in current_frame.matches_to_prev:
            if prev_idx >= len(self.state.previous_frame.features):
                continue
            if curr_idx >= len(current_frame.features):
                continue
                
            prev_feat = self.state.previous_frame.features[prev_idx]
            curr_feat = current_frame.features[curr_idx]
            
            prev_pts.append([prev_feat.x, prev_feat.y])
            curr_pts.append([curr_feat.x, curr_feat.y])
            
            if prev_feat.world_position is not None:
                prev_3d.append(prev_feat.world_position.copy())
                has_3d_points = True
            else:
                prev_3d.append(None)
                
        if len(prev_pts) < 8:
            return False
            
        prev_pts_np = np.array(prev_pts, dtype=np.float32)
        curr_pts_np = np.array(curr_pts, dtype=np.float32)
        
        K = self.camera_intrinsics.matrix
        
        if has_3d_points:
            valid_3d_indices = [i for i, p in enumerate(prev_3d) if p is not None]
            
            if len(valid_3d_indices) >= 4:
                object_points = np.array([prev_3d[i] for i in valid_3d_indices], dtype=np.float32)
                image_points = np.array([curr_pts[i] for i in valid_3d_indices], dtype=np.float32)
                
                try:
                    success, rvec, tvec, inliers = cv2.solvePnPRansac(
                        object_points,
                        image_points,
                        K,
                        self.camera_intrinsics.dist_coeffs,
                        iterationsCount=self.RANSAC_ITERATIONS,
                        reprojectionError=self.RANSAC_THRESHOLD,
                        confidence=0.999
                    )
                    
                    if success:
                        R, _ = cv2.Rodrigues(rvec)
                        
                        current_frame.pose.rotation = R
                        current_frame.pose.translation = tvec.flatten()
                        
                        self.state.inlier_points = len(inliers) if inliers is not None else 0
                        
                        return True
                        
                except Exception as e:
                    print(f"PnP RANSAC错误: {e}")
                    
        try:
            E, mask = cv2.findEssentialMat(
                curr_pts_np,
                prev_pts_np,
                K,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.0
            )
            
            if E is None:
                return False
                
            self.state.inlier_points = np.sum(mask) if mask is not None else len(prev_pts)
            
            _, R, t, mask_pose = cv2.recoverPose(E, curr_pts_np, prev_pts_np, K)
            
            current_frame.pose.rotation = R
            current_frame.pose.translation = t.flatten()
            
            try:
                points_4d = cv2.triangulatePoints(
                    self.state.previous_frame.pose.matrix[:3],
                    current_frame.pose.matrix[:3],
                    prev_pts_np.T,
                    curr_pts_np.T
                )
                
                points_3d = points_4d[:3] / points_4d[3]
                
                for i, (prev_idx, curr_idx) in enumerate(current_frame.matches_to_prev):
                    if i >= len(points_3d[0]):
                        continue
                        
                    if mask_pose is not None and i < len(mask_pose) and mask_pose[i] == 0:
                        continue
                        
                    z = points_3d[2, i]
                    if z > 0.1 and z < 100.0:
                        point_3d = points_3d[:, i].flatten()
                        
                        if curr_idx < len(current_frame.features):
                            current_frame.features[curr_idx].world_position = point_3d.copy()
                            
            except Exception as e:
                pass
                
            return True
            
        except Exception as e:
            print(f"本质矩阵估计错误: {e}")
            return False
            
    def _update_state(self, current_frame: Frame):
        self.state.relative_pose = current_frame.pose
        
        if self.state.reference_keyframe is not None:
            ref_pose = self.state.reference_keyframe.pose
            self.state.absolute_pose = SE3Pose.from_matrix(
                ref_pose.matrix @ current_frame.pose.matrix
            )
        else:
            self.state.absolute_pose = current_frame.pose.copy()
            
        self.state.previous_frame = current_frame
        self.state.current_frame = current_frame
        
        self.state.num_frames_processed += 1
        
        if self.state.tracked_points > 0:
            self.state.tracking_quality = min(1.0, self.state.inlier_points / self.state.tracked_points)
        else:
            self.state.tracking_quality = 0.0
            
        self._frame_buffer.append(current_frame)
        self._pose_history.append(self.state.absolute_pose.to_dict())
        
    def _should_create_keyframe(self) -> bool:
        if self.state.reference_keyframe is None:
            return True
            
        if self.state.tracked_points < self.KEYFRAME_MIN_TRACKED:
            return True
            
        translation_mag = np.linalg.norm(self.state.relative_pose.translation)
        if translation_mag > self.KEYFRAME_MAX_TRANSLATION:
            return True
            
        rotation_angle = np.arccos((np.trace(self.state.relative_pose.rotation) - 1) / 2)
        if abs(rotation_angle) > self.KEYFRAME_MAX_ROTATION:
            return True
            
        return False
        
    def _create_keyframe(self, current_frame: Frame):
        current_frame.is_keyframe = True
        current_frame.keyframe_id = self.state.num_keyframes_created
        
        self.state.reference_keyframe = current_frame
        self.state.num_keyframes_created += 1
        
        print(f"创建关键帧 #{current_frame.keyframe_id}, 跟踪点: {self.state.tracked_points}")
        
    def _reset_tracking(self, current_frame: Frame):
        self.state.previous_frame = current_frame
        self.state.tracking_quality = 0.0
        
    def _get_next_frame_id(self) -> int:
        fid = self._next_frame_id
        self._next_frame_id += 1
        return fid
        
    def get_current_pose(self) -> SE3Pose:
        return self.state.absolute_pose.copy()
        
    def get_tracking_quality(self) -> float:
        return self.state.tracking_quality
        
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'is_initialized': self.state.is_initialized,
            'frames_processed': self.state.num_frames_processed,
            'keyframes_created': self.state.num_keyframes_created,
            'tracked_points': self.state.tracked_points,
            'inlier_points': self.state.inlier_points,
            'tracking_quality': self.state.tracking_quality,
            'current_pose': self.state.absolute_pose.to_dict()
        }
        
    def reset(self):
        self.state = VOState()
        self._frame_buffer.clear()
        self._pose_history.clear()
        self._next_frame_id = 0


class LightSLAM:
    def __init__(
        self,
        camera_intrinsics: Optional[CameraIntrinsics] = None
    ):
        self.camera_intrinsics = camera_intrinsics if camera_intrinsics else CameraIntrinsics()
        
        self.feature_extractor = FeatureExtractor(max_features=2000)
        self.visual_odometry = VisualOdometry(
            camera_intrinsics=self.camera_intrinsics,
            feature_extractor=self.feature_extractor
        )
        
        self.map = Map()
        
        self._is_running = False
        self._is_initialized = False
        
    def initialize(
        self,
        initial_frame: np.ndarray,
        timestamp: float = 0.0
    ) -> bool:
        success = self.visual_odometry.initialize(initial_frame, timestamp)
        
        if success:
            initial_pose = self.visual_odometry.get_current_pose()
            initial_frame = self.visual_odometry.state.current_frame
            
            if initial_frame:
                initial_frame.is_keyframe = True
                initial_frame.keyframe_id = self.map.get_next_keyframe_id()
                self.map.add_keyframe(initial_frame)
                
            self._is_initialized = True
            self._is_running = True
            
        return success
        
    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float = 0.0
    ) -> Tuple[bool, Dict[str, Any]]:
        if not self._is_initialized:
            success = self.initialize(frame, timestamp)
            return success, self.get_statistics()
            
        success = self.visual_odometry.process_frame(frame, timestamp)
        
        if success:
            current_frame = self.visual_odometry.state.current_frame
            
            if current_frame and current_frame.is_keyframe:
                self.map.add_keyframe(current_frame)
                
                for feat in current_frame.features:
                    if feat.world_position is not None and feat.track_id >= 0:
                        existing_point = None
                        for mid, mp in self.map.map_points.items():
                            if hasattr(mp, 'descriptor') and len(mp.descriptor) > 0 and len(feat.descriptor) > 0:
                                dist = np.linalg.norm(mp.descriptor.astype(np.float32) - feat.descriptor.astype(np.float32))
                                if dist < 50:
                                    existing_point = mp
                                    break
                                    
                        if existing_point is None:
                            map_point = MapPoint(
                                map_point_id=self.map.get_next_map_point_id(),
                                position=feat.world_position.copy(),
                                descriptor=feat.descriptor.copy() if len(feat.descriptor) > 0 else np.array([])
                            )
                            map_point.add_observation(current_frame.frame_id, feat.id)
                            self.map.add_map_point(map_point)
                        else:
                            existing_point.add_observation(current_frame.frame_id, feat.id)
                            
        self.map.remove_bad_map_points()
        
        return success, self.get_statistics()
        
    def get_current_pose(self) -> SE3Pose:
        return self.visual_odometry.get_current_pose()
        
    def get_map(self) -> Map:
        return self.map
        
    def get_tracking_quality(self) -> float:
        return self.visual_odometry.get_tracking_quality()
        
    def get_statistics(self) -> Dict[str, Any]:
        vo_stats = self.visual_odometry.get_statistics()
        map_stats = self.map.get_statistics()
        
        return {
            **vo_stats,
            **map_stats,
            'is_initialized': self._is_initialized,
            'is_running': self._is_running
        }
        
    def reset(self):
        self.visual_odometry.reset()
        self.map.clear()
        self._is_initialized = False
        self._is_running = False
        
    def project_point_to_image(
        self,
        world_point: np.ndarray,
        camera_pose: Optional[SE3Pose] = None
    ) -> Optional[np.ndarray]:
        if camera_pose is None:
            camera_pose = self.get_current_pose()
            
        R = camera_pose.rotation
        t = camera_pose.translation
        
        P_cam = R @ world_point + t
        
        if P_cam[2] <= 0:
            return None
            
        K = self.camera_intrinsics.matrix
        
        x_pixel = K[0, 0] * P_cam[0] / P_cam[2] + K[0, 2]
        y_pixel = K[1, 1] * P_cam[1] / P_cam[2] + K[1, 2]
        
        return np.array([x_pixel, y_pixel], dtype=np.float32)
        
    def is_point_visible(
        self,
        world_point: np.ndarray,
        camera_pose: Optional[SE3Pose] = None
    ) -> Tuple[bool, Optional[np.ndarray]]:
        image_point = self.project_point_to_image(world_point, camera_pose)
        
        if image_point is None:
            return False, None
            
        x, y = image_point
        
        if (0 <= x < self.camera_intrinsics.width and
            0 <= y < self.camera_intrinsics.height):
            return True, image_point
            
        return False, image_point
