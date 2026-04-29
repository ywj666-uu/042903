import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque

from src.physics import (
    Vector2D,
    VirtualRigidBody,
    ParticleSystem,
    Particle
)
from src.virtual_drag import TargetFolder
from ..events import (
    EventType,
    BaseEvent,
    GrabEvent,
    ThrowEvent,
    CollisionEvent,
    TargetEvent,
    ParticleEvent,
    get_event_bus
)


@dataclass
class VisualState:
    is_grabbing: bool = False
    is_throwing: bool = False
    current_position: Optional[Vector2D] = None
    current_velocity: Optional[Vector2D] = None
    predicted_trajectory: List[Vector2D] = field(default_factory=list)
    active_target: Optional[TargetFolder] = None
    grab_start_time: float = 0.0
    throw_power: float = 0.0


class VisualEffectsManager:
    GRAB_COLOR = (0, 255, 255)
    THROW_COLOR = (255, 200, 0)
    TRAJECTORY_COLOR = (100, 200, 255)
    GRAB_BURST_COLOR = (0, 255, 255)
    THROW_BURST_COLOR = (255, 200, 0)
    TRAIL_COLOR = (255, 255, 0)
    TARGET_HIT_COLOR = (100, 255, 100)
    COLLISION_COLOR = (255, 100, 100)

    def __init__(
        self,
        max_particles: int = 500,
        body_radius: float = 0.015
    ):
        self.body_radius = body_radius
        self.particle_system = ParticleSystem(
            max_particles=max_particles,
            gravity=Vector2D(0, 5.0)
        )

        self.event_bus = get_event_bus()
        self.state = VisualState()

        self._subscriber_ids: List[str] = []
        self._subscribe_to_events()

        self._target_folders: List[TargetFolder] = []

    def _subscribe_to_events(self):
        sub1 = self.event_bus.subscribe(
            callback=self._on_grab_start,
            event_types=[EventType.GRAB_START]
        )
        self._subscriber_ids.append(sub1)

        sub2 = self.event_bus.subscribe(
            callback=self._on_grab_update,
            event_types=[EventType.GRAB_UPDATE]
        )
        self._subscriber_ids.append(sub2)

        sub3 = self.event_bus.subscribe(
            callback=self._on_grab_end,
            event_types=[EventType.GRAB_END]
        )
        self._subscriber_ids.append(sub3)

        sub4 = self.event_bus.subscribe(
            callback=self._on_throw_start,
            event_types=[EventType.THROW_START]
        )
        self._subscriber_ids.append(sub4)

        sub5 = self.event_bus.subscribe(
            callback=self._on_throw_complete,
            event_types=[EventType.THROW_COMPLETE]
        )
        self._subscriber_ids.append(sub5)

        sub6 = self.event_bus.subscribe(
            callback=self._on_boundary_collision,
            event_types=[EventType.BOUNDARY_COLLISION]
        )
        self._subscriber_ids.append(sub6)

        sub7 = self.event_bus.subscribe(
            callback=self._on_target_enter,
            event_types=[EventType.TARGET_ENTER]
        )
        self._subscriber_ids.append(sub7)

        sub8 = self.event_bus.subscribe(
            callback=self._on_target_exit,
            event_types=[EventType.TARGET_EXIT]
        )
        self._subscriber_ids.append(sub8)

        sub9 = self.event_bus.subscribe(
            callback=self._on_target_hit,
            event_types=[EventType.TARGET_HIT]
        )
        self._subscriber_ids.append(sub9)

    def unsubscribe(self):
        for sub_id in self._subscriber_ids:
            self.event_bus.unsubscribe(sub_id)
        self._subscriber_ids.clear()

    def set_target_folders(self, targets: List[TargetFolder]):
        self._target_folders = targets.copy()

    def _on_grab_start(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        self.state.is_grabbing = True
        self.state.is_throwing = False
        self.state.current_position = event.position.copy()
        self.state.grab_start_time = time.time()

        self.particle_system.spawn_burst(
            position=event.position,
            count=20,
            speed_min=0.05,
            speed_max=0.15,
            color=self.GRAB_BURST_COLOR,
            size_min=2,
            size_max=6,
            life_min=0.3,
            life_max=0.6
        )

        print(f"[VisualEffects] Grab start at ({event.position.x:.3f}, {event.position.y:.3f})")

    def _on_grab_update(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        self.state.current_position = event.position.copy()

        if self.state.is_grabbing:
            velocity = self._get_velocity_estimate()
            if velocity and velocity.magnitude() > 0.01:
                self.particle_system.spawn_trail(
                    position=event.position,
                    velocity=velocity,
                    color=self.TRAIL_COLOR,
                    density=1
                )

    def _on_grab_end(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        self.state.is_grabbing = False

    def _on_throw_start(self, event: BaseEvent):
        if not isinstance(event, ThrowEvent):
            return

        self.state.is_throwing = True
        self.state.throw_power = event.throw_power

        self.particle_system.spawn_burst(
            position=event.start_position,
            count=25,
            speed_min=event.velocity.magnitude() * 0.3,
            speed_max=event.velocity.magnitude() * 0.8,
            color=self.THROW_BURST_COLOR,
            size_min=3,
            size_max=7,
            life_min=0.4,
            life_max=0.8
        )

        print(f"[VisualEffects] Throw start with power: {event.throw_power:.2f}")

    def _on_throw_complete(self, event: BaseEvent):
        if not isinstance(event, ThrowEvent):
            return

        self.state.is_throwing = False
        self.state.throw_power = 0.0

    def _on_boundary_collision(self, event: BaseEvent):
        if not isinstance(event, CollisionEvent):
            return

        self.particle_system.spawn_impact(
            position=event.position,
            velocity=event.velocity_before,
            count=15,
            color=self.COLLISION_COLOR
        )

    def _on_target_enter(self, event: BaseEvent):
        if not isinstance(event, TargetEvent):
            return

        self.state.active_target = next(
            (t for t in self._target_folders if t.target_id == event.target_id),
            None
        )

        self.particle_system.spawn_circular_burst(
            position=event.position,
            count=15,
            speed=0.1,
            color=(150, 255, 150),
            size=4,
            life=0.5
        )

    def _on_target_exit(self, event: BaseEvent):
        if not isinstance(event, TargetEvent):
            return

        self.state.active_target = None

    def _on_target_hit(self, event: BaseEvent):
        if not isinstance(event, TargetEvent):
            return

        self.particle_system.spawn_burst(
            position=event.position,
            count=30,
            speed_min=0.05,
            speed_max=0.2,
            color=self.TARGET_HIT_COLOR,
            size_min=3,
            size_max=8,
            life_min=0.5,
            life_max=1.0
        )

        print(f"[VisualEffects] Target hit: {event.target_name}")

    def _get_velocity_estimate(self) -> Optional[Vector2D]:
        return None

    def update(self, dt: Optional[float] = None):
        if dt is None:
            dt = 0.016

        self.particle_system.update(dt)

    def update_state(
        self,
        is_grabbing: bool,
        is_throwing: bool,
        current_position: Optional[Vector2D],
        current_velocity: Optional[Vector2D],
        predicted_trajectory: List[Vector2D],
        throw_power: float
    ):
        self.state.is_grabbing = is_grabbing
        self.state.is_throwing = is_throwing
        self.state.current_position = current_position
        self.state.current_velocity = current_velocity
        self.state.predicted_trajectory = predicted_trajectory
        self.state.throw_power = throw_power

    def draw_all(
        self,
        frame,
        screen_width: int = 640,
        screen_height: int = 480
    ):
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
        import numpy as np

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

        if not self.state.predicted_trajectory:
            return frame

        trajectory = self.state.predicted_trajectory

        for i in range(1, len(trajectory)):
            alpha = 1.0 - (i / len(trajectory)) * 0.8
            prev_pt = trajectory[i - 1]
            curr_pt = trajectory[i]

            prev_px = (int(prev_pt.x * screen_width), int(prev_pt.y * screen_height))
            curr_px = (int(curr_pt.x * screen_width), int(curr_pt.y * screen_height))

            color = tuple(int(c * alpha) for c in self.TRAJECTORY_COLOR)
            thickness = max(1, int(3 * alpha))

            cv2.line(frame, prev_px, curr_px, color, thickness)

        if len(trajectory) > 0 and self.state.throw_power > 0.01:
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

        particles = self.particle_system.get_particles()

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

        if self.state.current_position is None:
            return frame

        position = self.state.current_position
        velocity = self.state.current_velocity

        px = int(position.x * screen_width)
        py = int(position.y * screen_height)

        radius = int(self.body_radius * min(screen_width, screen_height))
        radius = max(8, min(radius, 30))

        if self.state.is_grabbing:
            color = self.GRAB_COLOR
        elif self.state.is_throwing:
            color = self.THROW_COLOR
        else:
            color = (150, 150, 150)

        cv2.circle(frame, (px, py), radius + 3, (0, 0, 0), 2)
        cv2.circle(frame, (px, py), radius, color, -1)

        inner_radius = int(radius * 0.6)
        lighter_color = tuple(min(255, c + 50) for c in color)
        cv2.circle(frame, (px, py), inner_radius, lighter_color, -1)

        if velocity and velocity.magnitude() > 0.02:
            speed = velocity.magnitude()
            arrow_length = min(int(speed * 200), 80)
            direction = velocity.normalized()

            end_px = px + int(direction.x * arrow_length)
            end_py = py + int(direction.y * arrow_length)

            arrow_color = tuple(min(255, c + 30) for c in color)
            cv2.arrowedLine(frame, (px, py), (end_px, end_py), arrow_color, 2, tipLength=0.3)

        if self.state.throw_power > 0.01:
            info_text = f"Power: {self.state.throw_power:.2f}"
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

    def reset(self):
        self.state = VisualState()
        self.particle_system.clear()
        print("[VisualEffectsManager] Reset complete")
