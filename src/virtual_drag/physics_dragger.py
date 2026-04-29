import time
import os
import math
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque

from src.hand_tracking import HandDetector, HandInfo, HandLandmark
from src.gesture import GestureResult, GestureRecognizer
from src.controller import SystemController
from src.physics import (
    Vector2D,
    VirtualRigidBody,
    PhysicsWorld,
    PhysicsConfig,
    ParticleSystem,
    Particle
)


@dataclass
class DragTarget:
    name: str
    path: str
    screen_region: Dict[str, float]
    color: Tuple[int, int, int] = (255, 0, 0)
    highlight_color: Tuple[int, int, int] = (255, 255, 100)
    is_highlighted: bool = False
    highlight_intensity: float = 0.0


@dataclass
class DragState:
    is_dragging: bool = False
    is_being_thrown: bool = False
    rigid_body: Optional[VirtualRigidBody] = None
    target_folder: Optional[DragTarget] = None
    throw_power: Dict[str, Any] = field(default_factory=dict)
    predicted_trajectory: List[Vector2D] = field(default_factory=list)
    drag_start_time: float = 0.0
    hold_duration: float = 0.0


@dataclass
class DropResult:
    success: bool
    target_folder: Optional[DragTarget]
    drop_position: Vector2D
    velocity: Vector2D
    throw_power: float
    message: str = ""
    impact_position: Optional[Vector2D] = None


class PhysicsDragger:
    BODY_COLOR_GRABBING = (0, 255, 255)
    BODY_COLOR_FLYING = (255, 200, 0)
    BODY_COLOR_IMPACT = (255, 100, 100)
    TRAIL_COLOR = (255, 255, 0)
    TRAJECTORY_COLOR = (100, 200, 255)

    def __init__(
        self,
        system_controller: SystemController,
        gravity: Vector2D = None,
        body_mass: float = 1.0,
        body_radius: float = 0.015,
        restitution: float = 0.6,
        friction: float = 0.3,
        drag_coefficient: float = 0.47,
        max_particles: int = 500
    ):
        self.system_controller = system_controller

        self.physics_config = PhysicsConfig(
            gravity=gravity if gravity is not None else Vector2D(0, 12.0),
            min_x=0.0,
            max_x=1.0,
            min_y=0.0,
            max_y=1.0
        )

        self.physics_world = PhysicsWorld(self.physics_config)

        self.body_mass = body_mass
        self.body_radius = body_radius
        self.restitution = restitution
        self.friction = friction
        self.drag_coefficient = drag_coefficient

        self._rigid_body: Optional[VirtualRigidBody] = None
        self._target_folders: List[DragTarget] = []

        self._drag_state = DragState()

        self._particle_system = ParticleSystem(
            max_particles=max_particles,
            gravity=Vector2D(0, 8.0)
        )

        self._position_smoothing: deque = deque(maxlen=5)
        self._last_update_time: Optional[float] = None

    def _create_rigid_body(self, position: Vector2D) -> VirtualRigidBody:
        body = VirtualRigidBody(
            position=position.copy(),
            velocity=Vector2D(0, 0),
            mass=self.body_mass,
            radius=self.body_radius,
            restitution=self.restitution,
            friction=self.friction,
            drag_coefficient=self.drag_coefficient
        )
        return body

    def add_target_folder(self, name: str, path: str, screen_region: Dict[str, float],
                          color: Tuple[int, int, int] = (255, 0, 0),
                          highlight_color: Tuple[int, int, int] = (255, 255, 100)) -> bool:
        expanded_path = os.path.expandvars(path)
        if not os.path.exists(expanded_path):
            try:
                os.makedirs(expanded_path)
            except Exception:
                return False

        target = DragTarget(
            name=name,
            path=expanded_path,
            screen_region=screen_region,
            color=color,
            highlight_color=highlight_color
        )
        self._target_folders.append(target)
        return True

    def set_target_folders(self, folders: List[Dict[str, Any]]):
        self._target_folders.clear()
        colors = [
            (255, 80, 80),
            (80, 255, 80),
            (80, 150, 255),
            (255, 255, 80),
            (255, 80, 255),
            (80, 255, 255)
        ]
        highlight_colors = [
            (255, 200, 200),
            (200, 255, 200),
            (200, 220, 255),
            (255, 255, 200),
            (255, 200, 255),
            (200, 255, 255)
        ]

        for i, folder in enumerate(folders):
            color = colors[i % len(colors)]
            highlight = highlight_colors[i % len(highlight_colors)]
            self.add_target_folder(
                name=folder.get('name', f'Folder_{i}'),
                path=folder.get('path', ''),
                screen_region=folder.get('screen_region', {'x': 0.7, 'y': 0.1 * i, 'width': 0.2, 'height': 0.2}),
                color=color,
                highlight_color=highlight
            )

    def get_target_folders(self) -> List[DragTarget]:
        return self._target_folders.copy()

    def _smooth_position(self, position: Vector2D) -> Vector2D:
        self._position_smoothing.append(position)
        
        if len(self._position_smoothing) < 2:
            return position.copy()

        avg_x = sum(p.x for p in self._position_smoothing) / len(self._position_smoothing)
        avg_y = sum(p.y for p in self._position_smoothing) / len(self._position_smoothing)

        return Vector2D(avg_x, avg_y)

    def start_grab(self, x: float, y: float):
        position = Vector2D(x, y)
        smoothed_position = self._smooth_position(position)

        if self._rigid_body is None:
            self._rigid_body = self._create_rigid_body(smoothed_position)
            self.physics_world.add_body(self._rigid_body)

        self._rigid_body.grab()
        self._rigid_body.set_position_directly(smoothed_position)

        self._drag_state.is_dragging = True
        self._drag_state.is_being_thrown = False
        self._drag_state.rigid_body = self._rigid_body
        self._drag_state.drag_start_time = time.time()
        self._drag_state.target_folder = None

        self._particle_system.spawn_burst(
            position=smoothed_position,
            count=15,
            speed_min=0.05,
            speed_max=0.15,
            color=self.BODY_COLOR_GRABBING,
            size_min=2,
            size_max=5,
            life_min=0.3,
            life_max=0.6
        )

    def update_grab(self, x: float, y: float) -> Optional[DragTarget]:
        if not self._drag_state.is_dragging or self._rigid_body is None:
            return None

        position = Vector2D(x, y)
        smoothed_position = self._smooth_position(position)

        self._rigid_body.set_position_directly(smoothed_position)

        current_time = time.time()
        self._drag_state.hold_duration = current_time - self._drag_state.drag_start_time

        target = self._check_in_target_region(smoothed_position)

        for t in self._target_folders:
            if t == target:
                t.is_highlighted = True
                t.highlight_intensity = min(1.0, t.highlight_intensity + 0.1)
            else:
                t.is_highlighted = False
                t.highlight_intensity = max(0.0, t.highlight_intensity - 0.05)

        self._drag_state.target_folder = target

        if self._rigid_body.get_average_velocity().magnitude() > 0.01:
            self._particle_system.spawn_trail(
                position=smoothed_position,
                velocity=self._rigid_body.get_average_velocity(),
                color=self.TRAIL_COLOR,
                density=1
            )

        if self._rigid_body.get_average_velocity().magnitude() > 0.02:
            self._drag_state.predicted_trajectory = self._rigid_body.predict_trajectory(
                steps=40,
                gravity=self.physics_config.gravity
            )
        else:
            self._drag_state.predicted_trajectory = []

        self._drag_state.throw_power = self._rigid_body.calculate_throw_power()

        return target

    def release_throw(self, x: float, y: float) -> DropResult:
        if not self._drag_state.is_dragging or self._rigid_body is None:
            return DropResult(
                success=False,
                target_folder=None,
                drop_position=Vector2D(x, y),
                velocity=Vector2D(0, 0),
                throw_power=0.0,
                message="Not currently grabbing"
            )

        release_velocity = self._rigid_body.get_average_velocity()
        throw_power = self._rigid_body.calculate_throw_power()['power']

        released_velocity = self._rigid_body.release(release_velocity)

        self._drag_state.is_dragging = False
        self._drag_state.is_being_thrown = True

        release_position = Vector2D(x, y)

        self._particle_system.spawn_burst(
            position=release_position,
            count=20,
            speed_min=release_velocity.magnitude() * 0.3,
            speed_max=release_velocity.magnitude() * 0.8,
            color=self.BODY_COLOR_FLYING,
            size_min=3,
            size_max=7,
            life_min=0.4,
            life_max=0.8
        )

        final_target = self._simulate_throw(release_position, released_velocity)

        for t in self._target_folders:
            t.is_highlighted = False
            t.highlight_intensity = 0.0

        if final_target:
            self._drag_state.target_folder = final_target
            return DropResult(
                success=True,
                target_folder=final_target,
                drop_position=release_position,
                velocity=released_velocity,
                throw_power=throw_power,
                message=f"Thrown into {final_target.name} with power {throw_power:.2f}!",
                impact_position=self._find_impact_position(release_position, released_velocity, final_target)
            )
        else:
            return DropResult(
                success=False,
                target_folder=None,
                drop_position=release_position,
                velocity=released_velocity,
                throw_power=throw_power,
                message="Thrown but missed all targets"
            )

    def _simulate_throw(self, start_position: Vector2D, velocity: Vector2D) -> Optional[DragTarget]:
        sim_body = VirtualRigidBody(
            position=start_position.copy(),
            velocity=velocity.copy(),
            mass=self.body_mass,
            radius=self.body_radius,
            restitution=self.restitution,
            friction=self.friction,
            drag_coefficient=self.drag_coefficient
        )

        dt = 0.016
        max_steps = 120

        for step in range(max_steps):
            sim_body.update(
                dt=dt,
                gravity=self.physics_config.gravity,
                air_density=self.physics_config.air_density,
                friction_coefficient=self.physics_config.friction_coefficient
            )

            sim_body.resolve_bounds_collision(
                min_x=self.physics_config.min_x,
                max_x=self.physics_config.max_x,
                min_y=self.physics_config.min_y,
                max_y=self.physics_config.max_y
            )

            target = self._check_in_target_region(sim_body.position)
            if target:
                return target

            if sim_body.velocity.magnitude() < 0.01:
                break

        return self._check_in_target_region(sim_body.position)

    def _find_impact_position(
        self,
        start_position: Vector2D,
        velocity: Vector2D,
        target: DragTarget
    ) -> Vector2D:
        region = target.screen_region
        cx = region.get('x', 0.7) + region.get('width', 0.2) / 2
        cy = region.get('y', 0.1) + region.get('height', 0.2) / 2
        return Vector2D(cx, cy)

    def _check_in_target_region(self, position: Vector2D) -> Optional[DragTarget]:
        for target in self._target_folders:
            region = target.screen_region
            rx = region.get('x', 0.7)
            ry = region.get('y', 0.1)
            rw = region.get('width', 0.2)
            rh = region.get('height', 0.2)

            if rx <= position.x <= rx + rw and ry <= position.y <= ry + rh:
                return target

        return None

    def process_gesture_for_drag(self, gesture_result: GestureResult) -> Optional[DropResult]:
        gesture_type = gesture_result.gesture_type
        hand_info = gesture_result.hand_info

        palm_center = HandDetector.get_palm_center(hand_info)
        x, y = palm_center.x, palm_center.y

        if gesture_type in ['fist', 'pinch_index_thumb']:
            if not self._drag_state.is_dragging:
                self.start_grab(x, y)
                return None

        elif gesture_type == 'open_palm':
            if self._drag_state.is_dragging:
                return self.release_throw(x, y)

        if self._drag_state.is_dragging:
            self.update_grab(x, y)

        return None

    def update_physics(self, dt: Optional[float] = None):
        self.physics_world.update(dt)
        self._particle_system.update(dt)

    def draw_visuals(
        self,
        frame,
        screen_width: int = 640,
        screen_height: int = 480
    ):
        import cv2
        import numpy as np

        display_frame = frame.copy()

        display_frame = self._draw_target_regions(display_frame, screen_width, screen_height)

        display_frame = self._draw_trajectory(display_frame, screen_width, screen_height)

        display_frame = self._draw_particles(display_frame, screen_width, screen_height)

        display_frame = self._draw_rigid_body(display_frame, screen_width, screen_height)

        return display_frame

    def _draw_target_regions(
        self,
        frame,
        screen_width: int,
        screen_height: int
    ):
        import cv2

        for target in self._target_folders:
            region = target.screen_region
            rx = int(region.get('x', 0.7) * screen_width)
            ry = int(region.get('y', 0.1) * screen_height)
            rw = int(region.get('width', 0.2) * screen_width)
            rh = int(region.get('height', 0.2) * screen_height)

            intensity = target.highlight_intensity

            if intensity > 0:
                base_color = np.array(target.color, dtype=np.float32)
                highlight_color = np.array(target.highlight_color, dtype=np.float32)
                color = tuple(
                    int(base_color[i] * (1 - intensity) + highlight_color[i] * intensity)
                    for i in range(3)
                )
                thickness = 2 + int(intensity * 3)
            else:
                color = target.color
                thickness = 2

            if intensity > 0.3:
                overlay = frame.copy()
                cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), color, -1)
                alpha = 0.2 + intensity * 0.3
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, thickness)

            label_y = ry - 10 if ry - 10 > 0 else ry + rh + 20
            cv2.putText(
                frame,
                target.name,
                (rx, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return frame

    def _draw_trajectory(
        self,
        frame,
        screen_width: int,
        screen_height: int
    ):
        import cv2

        if not self._drag_state.predicted_trajectory:
            return frame

        trajectory = self._drag_state.predicted_trajectory

        for i in range(1, len(trajectory)):
            alpha = 1.0 - (i / len(trajectory)) * 0.8
            prev_pt = trajectory[i - 1]
            curr_pt = trajectory[i]

            prev_px = (int(prev_pt.x * screen_width), int(prev_pt.y * screen_height))
            curr_px = (int(curr_pt.x * screen_width), int(curr_pt.y * screen_height))

            color = tuple(int(c * alpha) for c in self.TRAJECTORY_COLOR)
            thickness = max(1, int(3 * alpha))

            cv2.line(frame, prev_px, curr_px, color, thickness)

        if self._drag_state.throw_power.get('speed', 0) > 0.02:
            last_pt = trajectory[-1]
            last_px = (int(last_pt.x * screen_width), int(last_pt.y * screen_height))
            cv2.circle(frame, last_px, 6, self.TRAJECTORY_COLOR, -1)

        return frame

    def _draw_particles(
        self,
        frame,
        screen_width: int,
        screen_height: int
    ):
        import cv2
        import numpy as np

        particles = self._particle_system.get_particles()
        
        if not particles:
            return frame

        for p in particles:
            px = int(p.position.x * screen_width)
            py = int(p.position.y * screen_height)
            size = int(max(1, p.size))

            if px < 0 or px >= screen_width or py < 0 or py >= screen_height:
                continue

            alpha = p.opacity
            if alpha <= 0:
                continue

            color = p.color
            if alpha < 1.0:
                bg_color = frame[py, px]
                blended_color = tuple(
                    int(bg_color[i] * (1 - alpha) + color[i] * alpha)
                    for i in range(3)
                )
            else:
                blended_color = color

            cv2.circle(frame, (px, py), size, blended_color, -1)

        return frame

    def _draw_rigid_body(
        self,
        frame,
        screen_width: int,
        screen_height: int
    ):
        import cv2

        if self._rigid_body is None:
            return frame

        position = self._rigid_body.position
        velocity = self._rigid_body.velocity

        px = int(position.x * screen_width)
        py = int(position.y * screen_height)

        radius = int(self.body_radius * min(screen_width, screen_height))
        radius = max(8, min(radius, 30))

        if self._drag_state.is_dragging:
            color = self.BODY_COLOR_GRABBING
        elif self._drag_state.is_being_thrown:
            color = self.BODY_COLOR_FLYING
        else:
            color = (150, 150, 150)

        cv2.circle(frame, (px, py), radius + 3, (0, 0, 0), 2)
        cv2.circle(frame, (px, py), radius, color, -1)

        inner_radius = int(radius * 0.6)
        lighter_color = tuple(min(255, c + 50) for c in color)
        cv2.circle(frame, (px, py), inner_radius, lighter_color, -1)

        if velocity.magnitude() > 0.02:
            speed = velocity.magnitude()
            arrow_length = min(int(speed * 200), 80)
            direction = velocity.normalized()

            end_px = px + int(direction.x * arrow_length)
            end_py = py + int(direction.y * arrow_length)

            arrow_color = tuple(min(255, c + 30) for c in color)
            cv2.arrowedLine(frame, (px, py), (end_px, end_py), arrow_color, 2, tipLength=0.3)

        if self._drag_state.throw_power:
            speed = self._drag_state.throw_power.get('speed', 0)
            power = self._drag_state.throw_power.get('power', 0)

            if speed > 0.01:
                info_text = f"Speed: {speed:.2f} | Power: {power:.2f}"
                cv2.putText(
                    frame,
                    info_text,
                    (10, screen_height - 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        return frame

    def is_dragging(self) -> bool:
        return self._drag_state.is_dragging

    def is_being_thrown(self) -> bool:
        return self._drag_state.is_being_thrown

    def get_drag_state(self) -> DragState:
        return self._drag_state

    def reset(self):
        self._drag_state = DragState()
        self._rigid_body = None
        self.physics_world.clear_bodies()
        self._particle_system.clear()
        self._position_smoothing.clear()
        self._last_update_time = None

        for t in self._target_folders:
            t.is_highlighted = False
            t.highlight_intensity = 0.0
