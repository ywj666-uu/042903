import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from collections import deque

from .vector2d import Vector2D
from .rigid_body import VirtualRigidBody
from .physics_world import PhysicsWorld, PhysicsConfig
from ..events import (
    EventType,
    BaseEvent,
    GrabEvent,
    ThrowEvent,
    CollisionEvent,
    get_event_bus
)


@dataclass
class PhysicsEngineState:
    is_grabbing: bool = False
    is_throwing: bool = False
    rigid_body: Optional[VirtualRigidBody] = None
    grab_start_position: Optional[Vector2D] = None
    throw_start_position: Optional[Vector2D] = None
    throw_velocity: Optional[Vector2D] = None
    throw_power: float = 0.0
    predicted_trajectory: List[Vector2D] = field(default_factory=list)
    grab_position_history: deque = field(default_factory=lambda: deque(maxlen=30))
    grab_velocity_history: deque = field(default_factory=lambda: deque(maxlen=30))


class PhysicsEngine:
    GRAB_COLOR = (0, 255, 255)
    THROW_COLOR = (255, 200, 0)
    TRAJECTORY_COLOR = (100, 200, 255)

    def __init__(
        self,
        gravity: Vector2D = None,
        body_mass: float = 1.0,
        body_radius: float = 0.015,
        restitution: float = 0.6,
        friction: float = 0.3,
        drag_coefficient: float = 0.47,
        min_x: float = 0.0,
        max_x: float = 1.0,
        min_y: float = 0.0,
        max_y: float = 1.0
    ):
        self.gravity = gravity if gravity is not None else Vector2D(0, 12.0)
        self.body_mass = body_mass
        self.body_radius = body_radius
        self.restitution = restitution
        self.friction = friction
        self.drag_coefficient = drag_coefficient

        self.physics_config = PhysicsConfig(
            gravity=self.gravity,
            min_x=min_x,
            max_x=max_x,
            min_y=min_y,
            max_y=max_y
        )

        self.physics_world = PhysicsWorld(self.physics_config)
        self.event_bus = get_event_bus()

        self.state = PhysicsEngineState()

        self._subscriber_ids: List[str] = []
        self._subscribe_to_events()

        self._last_update_time: Optional[float] = None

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

    def unsubscribe(self):
        for sub_id in self._subscriber_ids:
            self.event_bus.unsubscribe(sub_id)
        self._subscriber_ids.clear()

    def _on_grab_start(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        if self.state.is_grabbing:
            return

        position = event.position.copy()

        self.state.rigid_body = VirtualRigidBody(
            position=position,
            velocity=Vector2D(0, 0),
            mass=self.body_mass,
            radius=self.body_radius,
            restitution=self.restitution,
            friction=self.friction,
            drag_coefficient=self.drag_coefficient
        )

        self.state.rigid_body.grab()

        self.physics_world.clear_bodies()
        self.physics_world.add_body(self.state.rigid_body)

        self.state.is_grabbing = True
        self.state.is_throwing = False
        self.state.grab_start_position = position.copy()
        self.state.grab_position_history.clear()
        self.state.grab_velocity_history.clear()

        self._add_position_to_history(position)

        print(f"[PhysicsEngine] Grab started at ({position.x:.3f}, {position.y:.3f})")

    def _on_grab_update(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        if not self.state.is_grabbing or not self.state.rigid_body:
            return

        position = event.position.copy()
        self.state.rigid_body.set_position_directly(position)

        self._add_position_to_history(position)

        if len(self.state.grab_velocity_history) >= 2:
            velocity = self._get_average_velocity()
            if velocity.magnitude() > 0.02:
                self.state.predicted_trajectory = self.state.rigid_body.predict_trajectory(
                    steps=40,
                    gravity=self.gravity
                )
            else:
                self.state.predicted_trajectory = []
        else:
            self.state.predicted_trajectory = []

    def _on_grab_end(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        if not self.state.is_grabbing or not self.state.rigid_body:
            return

        release_position = event.position.copy()

        release_velocity = self._get_average_velocity()
        throw_power = self._calculate_throw_power(release_velocity)

        self.state.rigid_body.release(release_velocity)

        self.state.is_grabbing = False
        self.state.is_throwing = True
        self.state.throw_start_position = release_position.copy()
        self.state.throw_velocity = release_velocity.copy()
        self.state.throw_power = throw_power

        self.event_bus.publish_throw_start(
            start_position=release_position,
            velocity=release_velocity,
            throw_power=throw_power,
            body_mass=self.body_mass,
            source="physics_engine"
        )

        print(f"[PhysicsEngine] Throw started with velocity ({release_velocity.x:.3f}, {release_velocity.y:.3f}), power: {throw_power:.2f}")

    def _add_position_to_history(self, position: Vector2D):
        timestamp = time.time()
        self.state.grab_position_history.append({
            'x': position.x,
            'y': position.y,
            'timestamp': timestamp
        })

        if len(self.state.grab_position_history) >= 2:
            current = self.state.grab_position_history[-1]
            previous = self.state.grab_position_history[-2]
            dt = current['timestamp'] - previous['timestamp']

            if dt > 0:
                vx = (current['x'] - previous['x']) / dt
                vy = (current['y'] - previous['y']) / dt
                self.state.grab_velocity_history.append({
                    'vx': vx,
                    'vy': vy,
                    'timestamp': timestamp
                })

    def _get_average_velocity(self, window_size: int = 10) -> Vector2D:
        if len(self.state.grab_velocity_history) < 1:
            return Vector2D(0, 0)

        recent = list(self.state.grab_velocity_history)[-window_size:]
        avg_vx = sum(v['vx'] for v in recent) / len(recent)
        avg_vy = sum(v['vy'] for v in recent) / len(recent)

        return Vector2D(avg_vx, avg_vy)

    def _calculate_throw_power(self, velocity: Vector2D) -> float:
        speed = velocity.magnitude()
        return speed * self.body_mass

    def update(self, dt: Optional[float] = None):
        if dt is None:
            current_time = time.time()
            if self._last_update_time is None:
                self._last_update_time = current_time
                dt = 0.016
            else:
                dt = current_time - self._last_update_time
                self._last_update_time = current_time

        dt = min(dt, 0.1)

        if self.state.is_throwing and self.state.rigid_body:
            previous_velocity = self.state.rigid_body.velocity.copy()

            self.physics_world.update(dt)

            body = self.state.rigid_body

            collision = body.check_bounds_collision(
                min_x=self.physics_config.min_x,
                max_x=self.physics_config.max_x,
                min_y=self.physics_config.min_y,
                max_y=self.physics_config.max_y
            )

            if collision.has_collision:
                self.event_bus.publish_boundary_collision(
                    position=body.position.copy(),
                    normal=collision.normal,
                    penetration=collision.penetration,
                    velocity_before=previous_velocity,
                    velocity_after=body.velocity.copy(),
                    source="physics_engine"
                )

            if body.velocity.magnitude() < 0.01:
                self._complete_throw()
        else:
            self.physics_world.update(dt)

    def _complete_throw(self):
        if not self.state.is_throwing:
            return

        self.state.is_throwing = False
        self.state.predicted_trajectory = []

        if self.state.throw_velocity and self.state.throw_start_position:
            self.event_bus.publish_throw_complete(
                start_position=self.state.throw_start_position,
                velocity=self.state.throw_velocity,
                throw_power=self.state.throw_power,
                body_mass=self.body_mass,
                source="physics_engine"
            )

            print(f"[PhysicsEngine] Throw completed")

    def get_state(self) -> PhysicsEngineState:
        return self.state

    def is_grabbing(self) -> bool:
        return self.state.is_grabbing

    def is_throwing(self) -> bool:
        return self.state.is_throwing

    def get_current_position(self) -> Optional[Vector2D]:
        if self.state.rigid_body:
            return self.state.rigid_body.position.copy()
        return None

    def get_current_velocity(self) -> Optional[Vector2D]:
        if self.state.rigid_body:
            return self.state.rigid_body.velocity.copy()
        return None

    def get_predicted_trajectory(self) -> List[Vector2D]:
        return self.state.predicted_trajectory.copy()

    def get_throw_power(self) -> float:
        return self.state.throw_power

    def set_gravity(self, gravity: Vector2D):
        self.gravity = gravity
        self.physics_config.gravity = gravity

    def set_body_mass(self, mass: float):
        self.body_mass = mass

    def set_bounds(self, min_x: float, max_x: float, min_y: float, max_y: float):
        self.physics_config.min_x = min_x
        self.physics_config.max_x = max_x
        self.physics_config.min_y = min_y
        self.physics_config.max_y = max_y

    def reset(self):
        self.state = PhysicsEngineState()
        self.physics_world.clear_bodies()
        self._last_update_time = None
        print("[PhysicsEngine] Reset complete")
