import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time

from .frame import CameraIntrinsics, SE3Pose, MapPoint
from .visual_odometry import LightSLAM


@dataclass
class VirtualObject:
    object_id: str = ""
    
    model_path: str = ""
    object_type: str = "component"
    
    world_position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    world_rotation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    
    scale: float = 1.0
    
    vertices: np.ndarray = field(default_factory=lambda: np.array([]))
    faces: List[List[int]] = field(default_factory=list)
    
    color: Tuple[int, int, int] = (0, 150, 255)
    alpha: float = 0.7
    
    wireframe: bool = False
    show_edges: bool = True
    
    bounding_box_min: np.ndarray = field(default_factory=lambda: np.array([-0.5, -0.5, -0.5]))
    bounding_box_max: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5]))
    
    def get_bounding_box_vertices(self) -> np.ndarray:
        min_p = self.bounding_box_min * self.scale
        max_p = self.bounding_box_max * self.scale
        
        return np.array([
            [min_p[0], min_p[1], min_p[2]],
            [max_p[0], min_p[1], min_p[2]],
            [max_p[0], max_p[1], min_p[2]],
            [min_p[0], max_p[1], min_p[2]],
            [min_p[0], min_p[1], max_p[2]],
            [max_p[0], min_p[1], max_p[2]],
            [max_p[0], max_p[1], max_p[2]],
            [min_p[0], max_p[1], max_p[2]],
        ])
        
    def get_transformation_matrix(self) -> np.ndarray:
        R = self._euler_to_rotation_matrix(self.world_rotation)
        t = self.world_position
        
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        
        return T
        
    def _euler_to_rotation_matrix(self, euler: np.ndarray) -> np.ndarray:
        rx, ry, rz = euler
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(rx), -np.sin(rx)],
            [0, np.sin(rx), np.cos(rx)]
        ])
        
        Ry = np.array([
            [np.cos(ry), 0, np.sin(ry)],
            [0, 1, 0],
            [-np.sin(ry), 0, np.cos(ry)]
        ])
        
        Rz = np.array([
            [np.cos(rz), -np.sin(rz), 0],
            [np.sin(rz), np.cos(rz), 0],
            [0, 0, 1]
        ])
        
        return Rz @ Ry @ Rx


@dataclass
class DepthMap:
    width: int = 640
    height: int = 480
    
    depth_values: np.ndarray = field(default_factory=lambda: np.array([]))
    confidence: np.ndarray = field(default_factory=lambda: np.array([]))
    
    min_depth: float = 0.1
    max_depth: float = 10.0
    
    def __post_init__(self):
        if self.depth_values.size == 0:
            self.depth_values = np.full((self.height, self.width), self.max_depth, dtype=np.float32)
        if self.confidence.size == 0:
            self.confidence = np.ones((self.height, self.width), dtype=np.float32)
            
    def get_depth_at(self, x: int, y: int) -> float:
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.depth_values[y, x]
        return self.max_depth
        
    def set_depth_at(self, x: int, y: int, depth: float, conf: float = 1.0):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.depth_values[y, x] = np.clip(depth, self.min_depth, self.max_depth)
            self.confidence[y, x] = np.clip(conf, 0.0, 1.0)
            
    def to_colormap(self) -> np.ndarray:
        normalized = np.clip(
            (self.depth_values - self.min_depth) / (self.max_depth - self.min_depth),
            0.0, 1.0
        )
        normalized = (1.0 - normalized) * 255
        normalized = normalized.astype(np.uint8)
        
        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        
    def update_from_map_points(
        self,
        map_points: List[MapPoint],
        camera_intrinsics: CameraIntrinsics,
        camera_pose: SE3Pose
    ):
        fx, fy = camera_intrinsics.fx, camera_intrinsics.fy
        cx, cy = camera_intrinsics.cx, camera_intrinsics.cy
        
        R_wc = camera_pose.rotation_matrix
        t_wc = camera_pose.translation
        
        R_cw = R_wc.T
        t_cw = -R_cw @ t_wc
        
        for mp in map_points:
            world_point = mp.position
            
            camera_point = R_cw @ world_point + t_cw
            
            if camera_point[2] <= 0.1:
                continue
                
            depth = camera_point[2]
            
            u = int(fx * camera_point[0] / camera_point[2] + cx)
            v = int(fy * camera_point[1] / camera_point[2] + cy)
            
            if 0 <= u < self.width and 0 <= v < self.height:
                conf = 0.5 + 0.5 * (len(mp.observations) / 10.0)
                conf = min(conf, 1.0)
                
                if self.confidence[v, u] < conf:
                    self.set_depth_at(u, v, depth, conf)
                    
        if self.depth_values.size > 0:
            kernel = np.ones((5, 5), np.float32) / 25
            
            valid_mask = (self.depth_values < self.max_depth) & (self.confidence > 0.3)
            
            if np.any(valid_mask):
                blurred_depths = cv2.filter2D(self.depth_values.astype(np.float32), -1, kernel)
                blurred_conf = cv2.filter2D(self.confidence.astype(np.float32), -1, kernel)
                
                self.depth_values = np.where(
                    valid_mask,
                    self.depth_values,
                    np.where(blurred_conf > 0.1, blurred_depths, self.depth_values)
                )
                
    def inpaint_missing_depths(self):
        mask = (self.depth_values >= self.max_depth * 0.95) | (self.confidence < 0.3)
        
        if np.any(mask):
            mask_uint8 = mask.astype(np.uint8) * 255
            
            depth_normalized = ((self.depth_values - self.min_depth) / (self.max_depth - self.min_depth) * 255).astype(np.uint8)
            
            inpainted = cv2.inpaint(depth_normalized, mask_uint8, 3, cv2.INPAINT_TELEA)
            
            inpainted_depth = self.min_depth + (inpainted.astype(np.float32) / 255.0) * (self.max_depth - self.min_depth)
            
            self.depth_values = np.where(mask, inpainted_depth, self.depth_values)
            self.confidence = np.where(mask, 0.3, self.confidence)


class OcclusionRenderer:
    FACE_EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    def __init__(
        self,
        camera_intrinsics: Optional[CameraIntrinsics] = None,
        slam_system: Optional[LightSLAM] = None
    ):
        self.camera_intrinsics = camera_intrinsics or CameraIntrinsics()
        self.slam = slam_system
        
        self._virtual_objects: Dict[str, VirtualObject] = {}
        
        self._depth_map: Optional[DepthMap] = None
        
        self._virtual_depth_buffer: Optional[np.ndarray] = None
        
        self._occlusion_enabled: bool = True
        
    def set_camera_intrinsics(self, intrinsics: CameraIntrinsics):
        self.camera_intrinsics = intrinsics
        
    def set_slam_system(self, slam: LightSLAM):
        self.slam = slam
        
    def enable_occlusion(self, enabled: bool = True):
        self._occlusion_enabled = enabled
        
    def add_virtual_object(self, obj: VirtualObject):
        self._virtual_objects[obj.object_id] = obj
        
    def remove_virtual_object(self, object_id: str) -> bool:
        if object_id in self._virtual_objects:
            del self._virtual_objects[object_id]
            return True
        return False
        
    def get_virtual_object(self, object_id: str) -> Optional[VirtualObject]:
        return self._virtual_objects.get(object_id)
        
    def clear_virtual_objects(self):
        self._virtual_objects.clear()
        
    def create_box_object(
        self,
        object_id: str,
        world_position: np.ndarray,
        size_x: float,
        size_y: float,
        size_z: float,
        color: Tuple[int, int, int] = (0, 150, 255),
        rotation: Optional[np.ndarray] = None
    ) -> VirtualObject:
        obj = VirtualObject(
            object_id=object_id,
            object_type="box",
            world_position=world_position.copy(),
            world_rotation=rotation.copy() if rotation is not None else np.array([0.0, 0.0, 0.0]),
            color=color,
            bounding_box_min=np.array([-size_x / 2, -size_y / 2, -size_z / 2]),
            bounding_box_max=np.array([size_x / 2, size_y / 2, size_z / 2])
        )
        
        self.add_virtual_object(obj)
        return obj
        
    def create_component_object(
        self,
        component_id: str,
        world_position: np.ndarray,
        component_type: str,
        size: float = 0.3,
        color: Optional[Tuple[int, int, int]] = None
    ) -> VirtualObject:
        component_colors = {
            'pump': (0, 100, 255),
            'motor': (255, 100, 0),
            'valve': (0, 200, 0),
            'pipeline': (100, 100, 100),
            'bearing': (150, 150, 150),
            'gear': (200, 100, 50),
            'sensor': (0, 200, 200),
        }
        
        obj_color = color or component_colors.get(component_type, (0, 150, 255))
        
        obj = VirtualObject(
            object_id=component_id,
            object_type="component",
            world_position=world_position.copy(),
            color=obj_color,
            bounding_box_min=np.array([-size / 2, -size / 2, -size / 2]),
            bounding_box_max=np.array([size / 2, size / 2, size / 2])
        )
        
        self.add_virtual_object(obj)
        return obj
        
    def _update_depth_map(
        self,
        frame_width: int,
        frame_height: int,
        camera_pose: SE3Pose
    ):
        if self._depth_map is None or self._depth_map.width != frame_width or self._depth_map.height != frame_height:
            self._depth_map = DepthMap(width=frame_width, height=frame_height)
            self._virtual_depth_buffer = np.full((frame_height, frame_width), np.inf, dtype=np.float32)
            
        if self.slam and self.slam.map:
            map_points = list(self.slam.map.map_points.values())
            if map_points:
                self._depth_map.update_from_map_points(
                    map_points,
                    self.camera_intrinsics,
                    camera_pose
                )
                self._depth_map.inpaint_missing_depths()
                
    def _project_points_to_image(
        self,
        points_3d: np.ndarray,
        camera_pose: SE3Pose
    ) -> Tuple[np.ndarray, np.ndarray]:
        R_wc = camera_pose.rotation_matrix
        t_wc = camera_pose.translation
        
        R_cw = R_wc.T
        t_cw = -R_cw @ t_wc
        
        points_cam = (R_cw @ points_3d.T).T + t_cw
        
        depths = points_cam[:, 2]
        
        fx, fy = self.camera_intrinsics.fx, self.camera_intrinsics.fy
        cx, cy = self.camera_intrinsics.cx, self.camera_intrinsics.cy
        
        valid_mask = depths > 0.1
        
        u = np.zeros(len(points_3d), dtype=np.float32)
        v = np.zeros(len(points_3d), dtype=np.float32)
        
        u[valid_mask] = fx * points_cam[valid_mask, 0] / depths[valid_mask] + cx
        v[valid_mask] = fy * points_cam[valid_mask, 1] / depths[valid_mask] + cy
        
        image_points = np.column_stack([u, v])
        
        return image_points, depths
        
    def _render_object(
        self,
        frame: np.ndarray,
        obj: VirtualObject,
        camera_pose: SE3Pose
    ) -> np.ndarray:
        result = frame.copy()
        
        bbox_vertices = obj.get_bounding_box_vertices()
        
        transform = obj.get_transformation_matrix()
        
        world_vertices = (transform[:3, :3] @ bbox_vertices.T).T + transform[:3, 3]
        
        image_points, depths = self._project_points_to_image(world_vertices, camera_pose)
        
        valid_mask = depths > 0.1
        if not np.any(valid_mask):
            return result
            
        avg_depth = np.mean(depths[valid_mask])
        
        if self._occlusion_enabled and self._depth_map is not None:
            min_image_u = int(np.min(image_points[valid_mask, 0]))
            max_image_u = int(np.max(image_points[valid_mask, 0]))
            min_image_v = int(np.min(image_points[valid_mask, 1]))
            max_image_v = int(np.max(image_points[valid_mask, 1]))
            
            h, w = frame.shape[:2]
            min_image_u = max(0, min_image_u)
            max_image_u = min(w - 1, max_image_u)
            min_image_v = max(0, min_image_v)
            max_image_v = min(h - 1, max_image_v)
            
            if max_image_u > min_image_u and max_image_v > min_image_v:
                scene_depths = self._depth_map.depth_values[min_image_v:max_image_v+1, min_image_u:max_image_u+1]
                
                closer_scene = np.any((scene_depths < avg_depth * 0.8) & (scene_depths < self._depth_map.max_depth * 0.9))
                
                if closer_scene:
                    obj.alpha = 0.3
                else:
                    obj.alpha = 0.7
        
        visible_image_points = image_points[valid_mask].astype(np.int32)
        
        if obj.wireframe:
            for edge in self.FACE_EDGES:
                if valid_mask[edge[0]] and valid_mask[edge[1]]:
                    pt1 = tuple(visible_image_points[list(valid_mask).index(True) if edge[0] in np.where(valid_mask)[0] else edge[0]])
                    pt2 = tuple(visible_image_points[list(valid_mask).index(True) if edge[1] in np.where(valid_mask)[0] else edge[1]])
                    
                    try:
                        cv2.line(result, (int(image_points[edge[0], 0]), int(image_points[edge[0], 1])),
                                (int(image_points[edge[1], 0]), int(image_points[edge[1], 1])),
                                obj.color, 2)
                    except Exception:
                        pass
        else:
            front_face = [0, 1, 2, 3]
            front_face_pts = []
            for idx in front_face:
                if valid_mask[idx]:
                    front_face_pts.append(image_points[idx])
            
            if len(front_face_pts) >= 3:
                front_face_pts = np.array(front_face_pts, dtype=np.int32)
                
                fill_overlay = result.copy()
                cv2.fillPoly(fill_overlay, [front_face_pts], obj.color)
                
                cv2.addWeighted(fill_overlay, obj.alpha, result, 1 - obj.alpha, 0, result)
                
        if obj.show_edges:
            for edge in self.FACE_EDGES:
                if valid_mask[edge[0]] and valid_mask[edge[1]]:
                    pt1 = (int(image_points[edge[0], 0]), int(image_points[edge[0], 1]))
                    pt2 = (int(image_points[edge[1], 0]), int(image_points[edge[1], 1]))
                    cv2.line(result, pt1, pt2, obj.color, 2)
                    
        center_idx = np.argmin(np.abs(depths - avg_depth))
        if valid_mask[center_idx]:
            cx, cy = int(image_points[center_idx, 0]), int(image_points[center_idx, 1])
            
            h, w = frame.shape[:2]
            if 0 <= cx < w and 0 <= cy < h:
                label_bg = np.zeros((30, 150, 3), dtype=np.uint8)
                cv2.putText(label_bg, f"Z: {avg_depth:.2f}m", (5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                            
                if cy + 30 < h and cx + 150 < w:
                    result[cy:cy+30, cx:cx+150] = np.where(
                        label_bg > 0,
                        label_bg,
                        result[cy:cy+30, cx:cx+150]
                    )
                    
        return result
        
    def render(
        self,
        frame: np.ndarray,
        camera_pose: Optional[SE3Pose] = None
    ) -> np.ndarray:
        if not self._virtual_objects:
            return frame.copy()
            
        h, w = frame.shape[:2]
        
        if camera_pose is None:
            if self.slam:
                camera_pose = self.slam.current_pose
            else:
                camera_pose = SE3Pose()
                
        self._update_depth_map(w, h, camera_pose)
        
        objects_with_depth = []
        for obj_id, obj in self._virtual_objects.items():
            center_world = obj.world_position
            
            R_wc = camera_pose.rotation_matrix
            t_wc = camera_pose.translation
            
            R_cw = R_wc.T
            t_cw = -R_cw @ t_wc
            
            center_cam = R_cw @ center_world + t_cw
            depth = center_cam[2]
            
            objects_with_depth.append((depth, obj))
            
        objects_with_depth.sort(key=lambda x: x[0], reverse=True)
        
        result = frame.copy()
        
        for depth, obj in objects_with_depth:
            result = self._render_object(result, obj, camera_pose)
            
        if self._depth_map is not None:
            debug_overlay = self._depth_map.to_colormap()
            debug_overlay = cv2.resize(debug_overlay, (w // 4, h // 4))
            
            dh, dw = debug_overlay.shape[:2]
            result[h - dh - 10:h - 10, 10:10 + dw] = debug_overlay
            
            cv2.putText(
                result,
                "深度图",
                (15, h - dh),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )
            
        return result
        
    def get_depth_map_visualization(self) -> Optional[np.ndarray]:
        if self._depth_map is not None:
            return self._depth_map.to_colormap()
        return None
        
    def update_objects_from_slam_map(self):
        if not self.slam or not self.slam.map:
            return
            
        map_points = list(self.slam.map.map_points.values())
        
        if len(map_points) < 10:
            return
            
        positions = np.array([mp.position for mp in map_points])
        
        min_pos = np.min(positions, axis=0)
        max_pos = np.max(positions, axis=0)
        center = (min_pos + max_pos) / 2
        
        existing_obj = self.get_virtual_object("slam_scene_bbox")
        if existing_obj is None:
            size_x = max_pos[0] - min_pos[0]
            size_y = max_pos[1] - min_pos[1]
            size_z = max_pos[2] - min_pos[2]
            
            self.create_box_object(
                "slam_scene_bbox",
                center,
                size_x, size_y, size_z,
                color=(0, 255, 0)
            )
