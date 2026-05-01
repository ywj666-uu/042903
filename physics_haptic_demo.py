import cv2
import numpy as np
import sys
from pathlib import Path
import time

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.physics import (
    PhysicsWorld,
    BodyType,
    ShapeType,
    MaterialType,
    MaterialProperties,
    RigidBody,
    ContactPoint,
    JointType,
    PhysicsGloveInterface,
    PhysicsGloveState,
    ContactForceHistory,
    ActionStatus,
    ForceConstraintType,
    ForceConstraint,
    PhysicsActionState,
    PhysicsDrivenActionExecutor,
    PhysicsEmbodiedGenerator
)

from src.embodied_ai.haptic_glove import (
    Finger,
    HandSide,
    FingerState,
    HandState,
    EmbodiedAction
)


class PhysicsHapticVisualizer:
    COLORS = {
        'static': (100, 100, 100),
        'dynamic': (0, 150, 255),
        'kinematic': (255, 150, 0),
        'contact': (0, 255, 0),
        'force': (255, 0, 255),
        'friction': (255, 0, 0),
        'glove': (0, 255, 255),
        'target': (255, 255, 0),
        'action_active': (0, 200, 100),
        'action_completed': (0, 255, 0),
        'action_failed': (0, 0, 255)
    }

    def __init__(self, width: int = 800, height: int = 600):
        self.width = width
        self.height = height
        
        self.view_scale = 400.0
        self.view_center_x = width // 2
        self.view_center_y = height // 2 + 50
        
        self.projection_matrix = np.array([
            [self.view_scale, 0, 0, self.view_center_x],
            [0, -self.view_scale, 0, self.view_center_y],
            [0, 0, -0.01, 0],
            [0, 0, 0, 1]
        ])
        
        self.camera_position = np.array([0.0, 1.0, -2.0])
        self.camera_lookat = np.array([0.0, 0.0, 1.0])
        
    def world_to_screen(self, point_3d: np.ndarray) -> Tuple[int, int]:
        relative = point_3d - self.camera_position
        
        forward = self.camera_lookat - self.camera_position
        forward = forward / np.linalg.norm(forward)
        
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right = right / np.linalg.norm(right)
        
        up = np.cross(right, forward)
        
        depth = np.dot(relative, forward)
        if depth <= 0:
            depth = 0.1
            
        proj_x = np.dot(relative, right) / depth
        proj_y = np.dot(relative, up) / depth
        
        screen_x = int(self.view_center_x + proj_x * self.view_scale)
        screen_y = int(self.view_center_y - proj_y * self.view_scale)
        
        return screen_x, screen_y
        
    def draw_world_axes(self, img: np.ndarray, origin: np.ndarray = None, scale: float = 0.5):
        if origin is None:
            origin = np.zeros(3)
            
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
        axes = [
            np.array([scale, 0, 0]),
            np.array([0, scale, 0]),
            np.array([0, 0, scale])
        ]
        
        ox, oy = self.world_to_screen(origin)
        
        for axis, color in zip(axes, colors):
            ex, ey = self.world_to_screen(origin + axis)
            cv2.line(img, (ox, oy), (ex, ey), color, 2)
            
    def draw_sphere(
        self,
        img: np.ndarray,
        position: np.ndarray,
        radius: float,
        color: Tuple[int, int, int],
        filled: bool = True
    ):
        cx, cy = self.world_to_screen(position)
        
        depth = np.dot(position - self.camera_position, 
                       self.camera_lookat - self.camera_position)
        if depth <= 0:
            return
            
        screen_radius = int(radius * self.view_scale / depth * 0.3)
        
        if screen_radius < 1:
            screen_radius = 1
            
        thickness = -1 if filled else 2
        cv2.circle(img, (cx, cy), screen_radius, color, thickness)
        
        if filled:
            cv2.circle(img, (cx, cy), screen_radius, (255, 255, 255), 1)
            
    def draw_box(
        self,
        img: np.ndarray,
        position: np.ndarray,
        half_extents: np.ndarray,
        rotation: np.ndarray,
        color: Tuple[int, int, int]
    ):
        vertices = [
            np.array([-1, -1, -1]),
            np.array([1, -1, -1]),
            np.array([1, 1, -1]),
            np.array([-1, 1, -1]),
            np.array([-1, -1, 1]),
            np.array([1, -1, 1]),
            np.array([1, 1, 1]),
            np.array([-1, 1, 1])
        ]
        
        world_vertices = []
        for v in vertices:
            local = v * half_extents
            world = position + rotation @ local
            world_vertices.append(self.world_to_screen(world))
            
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        
        for i, j in edges:
            cv2.line(img, world_vertices[i], world_vertices[j], color, 1)
            
    def draw_plane(
        self,
        img: np.ndarray,
        position: np.ndarray,
        normal: np.ndarray,
        color: Tuple[int, int, int]
    ):
        plane_size = 3.0
        
        if abs(normal[1]) > 0.9:
            corners = [
                position + np.array([-plane_size, 0, -plane_size]),
                position + np.array([plane_size, 0, -plane_size]),
                position + np.array([plane_size, 0, plane_size]),
                position + np.array([-plane_size, 0, plane_size])
            ]
        else:
            corners = [
                position + np.array([-plane_size, plane_size, 0]),
                position + np.array([plane_size, plane_size, 0]),
                position + np.array([plane_size, -plane_size, 0]),
                position + np.array([-plane_size, -plane_size, 0])
            ]
            
        screen_corners = [self.world_to_screen(c) for c in corners]
        
        pts = np.array(screen_corners, np.int32)
        cv2.polylines(img, [pts], True, color, 2)
        
        center = self.world_to_screen(position)
        cv2.circle(img, center, 3, color, -1)
        
    def draw_force_vector(
        self,
        img: np.ndarray,
        origin: np.ndarray,
        force: np.ndarray,
        color: Tuple[int, int, int],
        scale: float = 0.01
    ):
        force_mag = np.linalg.norm(force)
        if force_mag < 1e-6:
            return
            
        direction = force / force_mag
        endpoint = origin + direction * min(force_mag * scale, 1.0)
        
        ox, oy = self.world_to_screen(origin)
        ex, ey = self.world_to_screen(endpoint)
        
        cv2.arrowedLine(img, (ox, oy), (ex, ey), color, 2, tipLength=0.3)
        
    def draw_contact_point(
        self,
        img: np.ndarray,
        contact: ContactPoint
    ):
        cx, cy = self.world_to_screen(contact.position)
        
        cv2.circle(img, (cx, cy), 6, self.COLORS['contact'], -1)
        cv2.circle(img, (cx, cy), 8, (0, 0, 0), 1)
        
        normal_end = contact.position + contact.normal * 0.15
        nx, ny = self.world_to_screen(normal_end)
        cv2.arrowedLine(img, (cx, cy), (nx, ny), (0, 255, 0), 2)
        
        if contact.normal_force > 0:
            force_dir = contact.normal * contact.normal_force * 0.01
            fx, fy = self.world_to_screen(contact.position + force_dir)
            cv2.arrowedLine(img, (cx, cy), (fx, fy), (255, 0, 255), 1)
            
    def draw_rigid_body(
        self,
        img: np.ndarray,
        body: RigidBody
    ):
        if body.body_type == BodyType.STATIC:
            color = self.COLORS['static']
        elif body.body_type == BodyType.KINEMATIC:
            color = self.COLORS['kinematic']
        else:
            color = self.COLORS['dynamic']
            
        for shape in body.shapes:
            shape_pos = body.position + body.rotation @ shape.local_position
            shape_rot = body.rotation @ shape.local_rotation
            
            if shape.shape_type == ShapeType.SPHERE:
                self.draw_sphere(img, shape_pos, shape.radius, color)
            elif shape.shape_type == ShapeType.BOX:
                self.draw_box(img, shape_pos, shape.half_extents, shape_rot, color)
            elif shape.shape_type == ShapeType.PLANE:
                plane_normal = shape_rot[:, 1]
                self.draw_plane(img, shape_pos, plane_normal, color)
                
    def draw_glove_state(
        self,
        img: np.ndarray,
        glove: PhysicsGloveInterface,
        hand_side: HandSide
    ):
        physics_state = glove.get_physics_state(hand_side)
        hand_state = glove.get_hand_state(hand_side)
        
        hand_color = self.COLORS['glove']
        if physics_state.is_in_contact:
            hand_color = (0, 255, 150)
            
        for body_id in physics_state.finger_body_ids:
            body = glove.physics_world.get_body(body_id)
            if body:
                for shape in body.shapes:
                    pos = body.position + body.rotation @ shape.local_position
                    self.draw_sphere(img, pos, shape.radius * 1.2, hand_color, filled=False)
                    
        palm_body = glove.physics_world.get_body(physics_state.palm_body_id)
        if palm_body:
            for shape in palm_body.shapes:
                pos = palm_body.position + palm_body.rotation @ shape.local_position
                rot = palm_body.rotation @ shape.local_rotation
                self.draw_box(img, pos, shape.half_extents * 1.1, rot, hand_color)
                
        if physics_state.is_in_contact:
            contact_pos = palm_body.position if palm_body else np.zeros(3)
            self.draw_force_vector(
                img,
                contact_pos,
                physics_state.total_contact_force,
                self.COLORS['force'],
                scale=0.005
            )
            
    def draw_action_state(
        self,
        img: np.ndarray,
        action_state: PhysicsActionState,
        y_offset: int = 0
    ):
        h, w = img.shape[:2]
        
        panel_w = 350
        panel_h = 180
        panel_x = w - panel_w - 10
        panel_y = 10 + y_offset
        
        cv2.rectangle(img, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
        cv2.rectangle(img, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 150, 255), 1)
        
        if action_state.action:
            action_name = action_state.action.action_type
        else:
            action_name = "无"
            
        status_colors = {
            ActionStatus.PENDING: (150, 150, 150),
            ActionStatus.ACTIVE: self.COLORS['action_active'],
            ActionStatus.COMPLETED: self.COLORS['action_completed'],
            ActionStatus.FAILED: self.COLORS['action_failed'],
            ActionStatus.CANCELLED: (150, 150, 150)
        }
        
        status_color = status_colors.get(action_state.status, (150, 150, 150))
        
        cv2.putText(
            img,
            f"动作: {action_name}",
            (panel_x + 10, panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2
        )
        
        cv2.putText(
            img,
            f"状态: {action_state.status.value}",
            (panel_x + 10, panel_y + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )
        
        cv2.putText(
            img,
            f"耗时: {action_state.elapsed_time:.2f}秒",
            (panel_x + 10, panel_y + 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        cv2.putText(
            img,
            f"步数: {action_state.step_count}/{action_state.total_steps}",
            (panel_x + 10, panel_y + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        bar_w = 200
        bar_h = 12
        bar_x = panel_x + 10
        bar_y = panel_y + 105
        
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        
        fill_w = int(bar_w * action_state.progress)
        progress_color = (0, 255, 0) if action_state.progress < 1.0 else (0, 200, 0)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), progress_color, -1)
        
        cv2.putText(
            img,
            f"进度: {action_state.progress:.0%}",
            (bar_x + bar_w + 10, bar_y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )
        
        cv2.putText(
            img,
            f"目标握力: {action_state.target_grip_strength:.2f} | 当前: {action_state.current_grip_strength:.2f}",
            (panel_x + 10, panel_y + 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1
        )
        
        cv2.putText(
            img,
            f"接触力: {action_state.contact_force_magnitude:.2f} | 打滑比: {action_state.slip_ratio:.2f}",
            (panel_x + 10, panel_y + 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 165, 0),
            1
        )
        
        if action_state.status == ActionStatus.FAILED and action_state.error_message:
            cv2.putText(
                img,
                f"错误: {action_state.error_message}",
                (panel_x + 10, panel_y + 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 0, 255),
                1
            )
            
    def draw_force_constraints(
        self,
        img: np.ndarray,
        constraints: List[ForceConstraint],
        y_offset: int = 0
    ):
        h, w = img.shape[:2]
        
        panel_w = 300
        panel_h = 40 + len(constraints) * 40
        panel_x = 10
        panel_y = h - panel_h - 10 + y_offset
        
        if panel_h < 60:
            return
            
        cv2.rectangle(img, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
        cv2.rectangle(img, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (255, 165, 0), 1)
        
        cv2.putText(
            img,
            "【力约束状态】",
            (panel_x + 10, panel_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 165, 0),
            1
        )
        
        for i, constraint in enumerate(constraints):
            y = panel_y + 45 + i * 40
            
            if not constraint.is_active:
                color = (100, 100, 100)
                status_text = "禁用"
            elif constraint.check_achieved():
                color = (0, 255, 0)
                status_text = "达成"
            else:
                color = (0, 165, 255)
                status_text = "进行中"
                
            cv2.putText(
                img,
                f"{constraint.constraint_type.value}: {constraint.value:.2f} -> {constraint.achieved_value:.2f} [{status_text}]",
                (panel_x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1
            )
            
    def draw_glove_info_panel(
        self,
        img: np.ndarray,
        glove: PhysicsGloveInterface,
        hand_side: HandSide
    ):
        h, w = img.shape[:2]
        
        physics_state = glove.get_physics_state(hand_side)
        hand_state = glove.get_hand_state(hand_side)
        history = glove.get_contact_history(hand_side)
        
        panel_w = 320
        panel_h = 150
        panel_x = 10
        panel_y = h - panel_h - 200
        
        cv2.rectangle(img, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
        cv2.rectangle(img, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 255, 255), 1)
        
        hand_name = "左手" if hand_side == HandSide.LEFT else "右手"
        cv2.putText(
            img,
            f"【{hand_name}力觉反馈 - 物理驱动】",
            (panel_x + 10, panel_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )
        
        contact_status = "接触" if physics_state.is_in_contact else "空闲"
        contact_color = (0, 255, 0) if physics_state.is_in_contact else (150, 150, 150)
        cv2.putText(
            img,
            f"接触状态: {contact_status}",
            (panel_x + 10, panel_y + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            contact_color,
            1
        )
        
        cv2.putText(
            img,
            f"握力: {hand_state.grip_strength:.2f}",
            (panel_x + 10, panel_y + 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (200, 200, 200),
            1
        )
        
        total_force = np.linalg.norm(physics_state.total_contact_force)
        cv2.putText(
            img,
            f"环境反作用力: {total_force:.2f} N",
            (panel_x + 10, panel_y + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 0, 255),
            1
        )
        
        cv2.putText(
            img,
            f"接触深度: {physics_state.contact_depth:.4f} m",
            (panel_x + 10, panel_y + 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 200, 200),
            1
        )
        
        if physics_state.contact_material:
            cv2.putText(
                img,
                f"接触材质: {physics_state.contact_material.value}",
                (panel_x + 10, panel_y + 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (150, 200, 150),
                1
            )
            
        avg_force = history.get_average_normal()
        cv2.putText(
            img,
            f"平均接触力: {avg_force:.2f}",
            (panel_x + 180, panel_y + 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (150, 150, 150),
            1
        )


class PhysicsHapticDemo:
    MODES = {
        0: "物理引擎基础模拟",
        1: "力觉传感器-执行器闭环",
        2: "物理约束的具身动作",
        3: "综合演示（拧螺丝场景）"
    }

    def __init__(self, width: int = 1000, height: int = 700):
        self.width = width
        self.height = height
        
        self.running = False
        self.current_mode = 0
        
        self._initialize_physics()
        self._initialize_visualizer()
        
        self._frame_count = 0
        self._last_update = time.time()
        
    def _initialize_physics(self):
        print("[初始化] 创建物理世界...")
        self.physics_world = PhysicsWorld(
            gravity=np.array([0.0, -9.81, 0.0]),
            time_step=0.01
        )
        self.physics_world.set_solver_iterations(15)
        
        print("[初始化] 创建力反馈手套接口...")
        self.glove = PhysicsGloveInterface(
            self.physics_world,
            use_simulation=True
        )
        self.glove.set_force_gain(0.15)
        self.glove.set_vibration_damping(0.7)
        
        print("[初始化] 创建具身动作生成器...")
        self.embodied_generator = PhysicsEmbodiedGenerator(
            self.physics_world,
            self.glove,
            time_step=0.01
        )
        
        print("[初始化] 创建场景物体...")
        self._create_scene_objects()
        
    def _create_scene_objects(self):
        ground = self.physics_world.create_plane(
            name="ground",
            normal=np.array([0.0, 1.0, 0.0]),
            offset=-0.5,
            material=MaterialProperties.from_type(MaterialType.STEEL)
        )
        
        rubber_mat = MaterialProperties.from_type(MaterialType.RUBBER)
        
        self.screw_body = self.physics_world.create_cylinder(
            name="screw",
            radius=0.02,
            height=0.06,
            position=np.array([0.3, 0.0, 1.0]),
            body_type=BodyType.DYNAMIC,
            material=rubber_mat
        )
        self.screw_body_id = self.screw_body.body_id
        
        self.box_body = self.physics_world.create_box(
            name="workpiece",
            half_extents=np.array([0.1, 0.05, 0.1]),
            position=np.array([-0.2, 0.0, 1.2]),
            body_type=BodyType.DYNAMIC,
            material=MaterialProperties.from_type(MaterialType.WOOD)
        )
        self.box_body_id = self.box_body.body_id
        
        self.steel_box = self.physics_world.create_box(
            name="steel_block",
            half_extents=np.array([0.08, 0.08, 0.08]),
            position=np.array([0.0, 0.1, 0.8]),
            body_type=BodyType.STATIC,
            material=MaterialProperties.from_type(MaterialType.STEEL)
        )
        
        print(f"  螺丝体ID: {self.screw_body_id}")
        print(f"  工件体ID: {self.box_body_id}")
        
    def _initialize_visualizer(self):
        self.visualizer = PhysicsHapticVisualizer(self.width, self.height)
        
    def next_mode(self):
        self.current_mode = (self.current_mode + 1) % len(self.MODES)
        print(f"[模式切换] {self.MODES[self.current_mode]}")
        
    def _draw_mode_info(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        
        cv2.rectangle(img, (10, 10), (w - 10, 60), (0, 0, 0), -1)
        cv2.rectangle(img, (10, 10), (w - 10, 60), (0, 150, 255), 2)
        
        mode_name = self.MODES[self.current_mode]
        cv2.putText(
            img,
            f"[模式 {self.current_mode + 1}] {mode_name}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        help_text = "'m'切换模式 | 't'触发测试 | 'g'切换手套接触 | '1-4'预设动作 | 'q'退出"
        cv2.putText(
            img,
            help_text,
            (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )
        
        return img
        
    def _update_glove_simulation(self):
        self._frame_count += 1
        
        oscillation = np.sin(self._frame_count * 0.05) * 0.1
        
        right_wrist_pos = np.array([0.5 + oscillation, 0.0, 1.0])
        right_wrist_rot = np.array([0.0, 0.0, 0.0])
        
        if self.current_mode >= 1:
            target_flexion = 0.4 + np.sin(self._frame_count * 0.03) * 0.2
            finger_flexions = [target_flexion] * 5
        else:
            finger_flexions = [0.3, 0.5, 0.3, 0.2, 0.1]
            
        self.glove.set_hand_pose(
            HandSide.RIGHT,
            right_wrist_pos,
            right_wrist_rot,
            finger_flexions
        )
        
        left_wrist_pos = np.array([-0.5, 0.0, 1.0])
        self.glove.set_hand_pose(
            HandSide.LEFT,
            left_wrist_pos,
            np.zeros(3),
            [0.2, 0.2, 0.2, 0.2, 0.2]
        )
        
        self.glove.update()
        
    def _update_embodied_actions(self):
        self.embodied_generator.update(self.physics_world.time_step)
        
    def _process_physics_mode(self, img: np.ndarray) -> np.ndarray:
        display = img.copy()
        
        self.visualizer.draw_world_axes(display, np.zeros(3), 0.3)
        
        for body_id, body in self.physics_world._bodies.items():
            self.visualizer.draw_rigid_body(display, body)
            
        contacts = self.physics_world.get_contacts()
        for contact in contacts:
            self.visualizer.draw_contact_point(display, contact)
            
        stats = self.physics_world.get_statistics()
        h, w = display.shape[:2]
        
        cv2.putText(
            display,
            f"刚体数: {stats['num_bodies']} | 关节数: {stats['num_joints']}",
            (20, h - 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        cv2.putText(
            display,
            f"接触点数: {stats['num_contacts']} | 时间步: {stats['time_step']}s",
            (20, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        return display
        
    def _process_haptic_mode(self, img: np.ndarray) -> np.ndarray:
        display = img.copy()
        
        for body_id, body in self.physics_world._bodies.items():
            self.visualizer.draw_rigid_body(display, body)
            
        contacts = self.physics_world.get_contacts()
        for contact in contacts:
            self.visualizer.draw_contact_point(display, contact)
            
        self.visualizer.draw_glove_state(display, self.glove, HandSide.RIGHT)
        self.visualizer.draw_glove_state(display, self.glove, HandSide.LEFT)
        
        self.visualizer.draw_glove_info_panel(display, self.glove, HandSide.RIGHT)
        
        stats = self.glove.get_statistics()
        h, w = display.shape[:2]
        
        grip_color = (0, 255, 0) if stats['is_gripping'] else (150, 150, 150)
        cv2.putText(
            display,
            f"握持状态: {stats['is_gripping']}",
            (w - 200, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            grip_color,
            1
        )
        
        if stats['gripped_body'] is not None:
            cv2.putText(
                display,
                f"握持物体ID: {stats['gripped_body']}",
                (w - 200, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1
            )
            
        return display
        
    def _process_embodied_mode(self, img: np.ndarray) -> np.ndarray:
        display = img.copy()
        
        for body_id, body in self.physics_world._bodies.items():
            self.visualizer.draw_rigid_body(display, body)
            
        contacts = self.physics_world.get_contacts()
        for contact in contacts:
            self.visualizer.draw_contact_point(display, contact)
            
        self.visualizer.draw_glove_state(display, self.glove, HandSide.RIGHT)
        
        self.visualizer.draw_glove_info_panel(display, self.glove, HandSide.RIGHT)
        
        current_action = self.embodied_generator.get_executor().get_current_action()
        if current_action:
            self.visualizer.draw_action_state(display, current_action)
            
            if current_action.force_constraints:
                self.visualizer.draw_force_constraints(display, current_action.force_constraints)
                
        stats = self.embodied_generator.get_statistics()
        h, w = display.shape[:2]
        
        cv2.putText(
            display,
            f"动作队列: {stats['queue_size']} | 历史记录: {stats['history_size']}",
            (20, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        if stats['current_action_type']:
            cv2.putText(
                display,
                f"当前动作: {stats['current_action_type']} - {stats['current_status']}",
                (20, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1
            )
            
        return display
        
    def _process_comprehensive_mode(self, img: np.ndarray) -> np.ndarray:
        display = img.copy()
        
        for body_id, body in self.physics_world._bodies.items():
            self.visualizer.draw_rigid_body(display, body)
            
        contacts = self.physics_world.get_contacts()
        for contact in contacts:
            self.visualizer.draw_contact_point(display, contact)
            
        self.visualizer.draw_glove_state(display, self.glove, HandSide.RIGHT)
        
        self.visualizer.draw_glove_info_panel(display, self.glove, HandSide.RIGHT)
        
        current_action = self.embodied_generator.get_executor().get_current_action()
        if current_action:
            self.visualizer.draw_action_state(display, current_action)
            
            if current_action.force_constraints:
                self.visualizer.draw_force_constraints(display, current_action.force_constraints)
                
        h, w = display.shape[:2]
        
        cv2.rectangle(display, (10, 80), (w - 10, 140), (0, 0, 0), -1)
        cv2.rectangle(display, (10, 80), (w - 10, 140), (0, 150, 255), 1)
        
        cv2.putText(
            display,
            "【拧螺丝场景 - 物理约束具身交互】",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )
        
        cv2.putText(
            display,
            "按 '1' 抓取螺丝 | '2' 拧紧螺丝 | '3' 拧松螺丝 | '4' 释放 | 'g' 模拟手套接触",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (200, 200, 200),
            1
        )
        
        glove_stats = self.glove.get_statistics()
        executor_stats = self.embodied_generator.get_executor().get_statistics()
        
        status_text = f"物理反馈: 接触{'是' if glove_stats['right_contact'] else '否'} | "
        status_text += f"打滑比: {self.glove.get_physics_state(HandSide.RIGHT).slip_ratio:.2f} | "
        status_text += f"动作活跃: {'是' if executor_stats.get('current_status') == 'active' else '否'}"
        
        cv2.putText(
            display,
            status_text,
            (20, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (150, 200, 150),
            1
        )
        
        return display
        
    def _trigger_preset_action(self, action_num: int):
        print(f"[预设动作] 触发预设动作 {action_num}")
        
        if action_num == 1:
            action = self.embodied_generator.create_physically_constrained_action(
                'grip',
                target_position=np.array([0.3, 0.0, 1.0]),
                grip_strength=0.7,
                instructions='抓取螺丝（需克服静摩擦力）'
            )
            self.embodied_generator.get_executor().set_target_body(self.screw_body_id)
            self.embodied_generator.start_action(action, self.screw_body_id)
            
        elif action_num == 2:
            action = self.embodied_generator.create_physically_constrained_action(
                'screw_tighten',
                target_position=np.array([0.3, 0.0, 1.0]),
                grip_strength=0.5,
                force_parameters={
                    'torque': 0.8,
                    'rotation_count': 3.0
                },
                instructions='拧紧螺丝（物理约束，需克服螺纹摩擦）'
            )
            self.embodied_generator.get_executor().set_target_body(self.screw_body_id)
            self.embodied_generator.start_action(action, self.screw_body_id)
            
        elif action_num == 3:
            action = self.embodied_generator.create_physically_constrained_action(
                'screw_loosen',
                target_position=np.array([0.3, 0.0, 1.0]),
                grip_strength=0.5,
                force_parameters={
                    'torque': 0.6,
                    'rotation_count': 2.0
                },
                instructions='拧松螺丝'
            )
            self.embodied_generator.get_executor().set_target_body(self.screw_body_id)
            self.embodied_generator.start_action(action, self.screw_body_id)
            
        elif action_num == 4:
            action = self.embodied_generator.create_physically_constrained_action(
                'release',
                target_position=np.array([0.3, 0.0, 1.0]),
                instructions='释放物体'
            )
            self.embodied_generator.start_action(action)
            
    def _test_collision_force(self):
        print("[测试] 触发碰撞力测试...")
        
        test_sphere = self.physics_world.create_sphere(
            name="test_ball",
            radius=0.05,
            position=np.array([0.0, 0.5, 0.8]),
            body_type=BodyType.DYNAMIC,
            material=MaterialProperties.from_type(MaterialType.RUBBER)
        )
        
        print(f"  创建测试球体 ID: {test_sphere.body_id}")
        print(f"  初始位置: {test_sphere.position}")
        
    def _toggle_glove_contact(self):
        state = self.glove.get_physics_state(HandSide.RIGHT)
        
        if state.is_in_contact:
            self.glove.set_hand_pose(
                HandSide.RIGHT,
                np.array([0.8, 0.5, 1.0]),
                np.zeros(3),
                [0.1] * 5
            )
            print("[手套] 移开，解除接触")
        else:
            self.glove.set_hand_pose(
                HandSide.RIGHT,
                np.array([0.0, 0.05, 0.8]),
                np.zeros(3),
                [0.6] * 5
            )
            print("[手套] 移动到接触位置")
            
    def run(self):
        print("=" * 70)
        print("物理引擎 + 力觉反馈 + 具身交互 演示系统")
        print("基于物理约束的双向力觉交互重构")
        print("=" * 70)
        print()
        print("【核心技术】")
        print("  1. 轻量级物理引擎 (ODE/Mujoco风格)")
        print("     - 刚体动力学、碰撞检测、约束求解")
        print("     - 接触力、摩擦力、材料属性")
        print()
        print("  2. 力觉传感器-执行器闭环")
        print("     - 实时接收环境反作用力")
        print("     - 接触刚度、摩擦阻尼物理模拟")
        print("     - 力反馈不再凭空产生")
        print()
        print("  3. 物理时间步长绑定的具身动作")
        print("     - 动作生成与物理时间步同步")
        print("     - 动态修正握力与扭矩")
        print("     - 克服真实物理阻力才能完成")
        print()
        print("【操作说明】")
        print("  'm' - 切换工作模式")
        print("  't' - 触发碰撞力测试")
        print("  'g' - 切换手套接触状态")
        print("  '1' - 预设动作: 抓取螺丝")
        print("  '2' - 预设动作: 拧紧螺丝")
        print("  '3' - 预设动作: 拧松螺丝")
        print("  '4' - 预设动作: 释放")
        print("  'q' / 'ESC' - 退出程序")
        print("=" * 70)
        print()
        
        self.running = True
        
        cv2.namedWindow("物理引擎力觉交互演示", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("物理引擎力觉交互演示", self.width, self.height)
        
        try:
            while self.running:
                self.physics_world.step()
                
                self._update_glove_simulation()
                
                self._update_embodied_actions()
                
                display = np.ones((self.height, self.width, 3), dtype=np.uint8) * 30
                
                display = self._draw_mode_info(display)
                
                if self.current_mode == 0:
                    display = self._process_physics_mode(display)
                elif self.current_mode == 1:
                    display = self._process_haptic_mode(display)
                elif self.current_mode == 2:
                    display = self._process_embodied_mode(display)
                else:
                    display = self._process_comprehensive_mode(display)
                    
                cv2.imshow("物理引擎力觉交互演示", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    print("\n[用户] 退出程序")
                    break
                    
                elif key == ord('m'):
                    self.next_mode()
                    
                elif key == ord('t'):
                    self._test_collision_force()
                    
                elif key == ord('g'):
                    self._toggle_glove_contact()
                    
                elif key == ord('1'):
                    self._trigger_preset_action(1)
                    
                elif key == ord('2'):
                    self._trigger_preset_action(2)
                    
                elif key == ord('3'):
                    self._trigger_preset_action(3)
                    
                elif key == ord('4'):
                    self._trigger_preset_action(4)
                    
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"运行时错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()
            
    def stop(self):
        self.running = False
        
        executor = self.embodied_generator.get_executor()
        if executor.is_action_active():
            executor.cancel_current_action()
            
        cv2.destroyAllWindows()
        
        print("\n程序已退出")
        
        stats = self.physics_world.get_statistics()
        print(f"\n【运行统计】")
        print(f"  物理世界: {stats['num_bodies']} 个刚体, {stats['num_contacts']} 个接触点")
        
        glove_stats = self.glove.get_statistics()
        print(f"  力反馈手套: 握持 {glove_stats['is_gripping']}")
        
        embodied_stats = self.embodied_generator.get_statistics()
        print(f"  具身动作: 历史记录 {embodied_stats['history_size']} 个")


def main():
    demo = PhysicsHapticDemo(width=1000, height=700)
    demo.run()


if __name__ == "__main__":
    main()
