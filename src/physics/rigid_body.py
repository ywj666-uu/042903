import time
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from collections import deque

from .vector2d import Vector2D
from .vector3d import Vector3D


@dataclass
class Force:
    vector: Vector2D
    origin: Optional[Vector2D] = None
    duration: float = 0.0
    start_time: float = field(default_factory=time.time)

    def is_active(self, current_time: Optional[float] = None) -> bool:
        if current_time is None:
            current_time = time.time()
        if self.duration <= 0:
            return True
        return current_time - self.start_time < self.duration


@dataclass
class CollisionInfo:
    has_collision: bool
    normal: Vector2D
    penetration: float
    other: Optional[Any] = None


class VirtualRigidBody:
    def __init__(
        self,
        position: Vector2D = None,
        velocity: Vector2D = None,
        acceleration: Vector2D = None,
        mass: float = 1.0,
        radius: float = 0.02,
        restitution: float = 0.7,
        friction: float = 0.3,
        drag_coefficient: float = 0.47
    ):
        self.position = position if position is not None else Vector2D(0.5, 0.5)
        self.velocity = velocity if velocity is not None else Vector2D(0, 0)
        self.acceleration = acceleration if acceleration is not None else Vector2D(0, 0)
        
        self.mass = mass
        self.inverse_mass = 1.0 / mass if mass > 0 else 0.0
        self.radius = radius
        self.restitution = restitution
        self.friction = friction
        self.drag_coefficient = drag_coefficient

        self._forces: List[Force] = []
        self._is_kinematic = False
        self._is_static = False
        
        self._position_history: deque = deque(maxlen=120)
        self._velocity_history: deque = deque(maxlen=120)
        self._acceleration_history: deque = deque(maxlen=120)

        self._gravity_scale = 1.0
        self._is_being_held = False
        self._last_update_time: Optional[float] = None

    def set_kinematic(self, kinematic: bool = True):
        self._is_kinematic = kinematic
        if kinematic:
            self.velocity = Vector2D(0, 0)
            self.acceleration = Vector2D(0, 0)

    def set_static(self, static: bool = True):
        self._is_static = static
        if static:
            self.velocity = Vector2D(0, 0)
            self.acceleration = Vector2D(0, 0)

    def is_kinematic(self) -> bool:
        return self._is_kinematic

    def is_static(self) -> bool:
        return self._is_static

    def apply_force(self, force: Vector2D, duration: float = 0.0):
        self._forces.append(Force(
            vector=force,
            duration=duration
        ))

    def apply_impulse(self, impulse: Vector2D):
        if not self._is_static:
            self.velocity = self.velocity + impulse * self.inverse_mass

    def set_velocity_directly(self, velocity: Vector2D):
        if not self._is_static:
            self.velocity = velocity

    def set_position_directly(self, position: Vector2D):
        self.position = position

    def grab(self):
        self._is_being_held = True
        self.set_kinematic(True)
        self.velocity = Vector2D(0, 0)

    def release(self, release_velocity: Optional[Vector2D] = None) -> Vector2D:
        self._is_being_held = False
        self.set_kinematic(False)
        
        if release_velocity is not None:
            self.velocity = release_velocity
        
        return self.velocity.copy()

    def is_being_held(self) -> bool:
        return self._is_being_held

    def _calculate_gravity_force(self, gravity: Vector2D) -> Vector2D:
        if self._is_being_held or self._is_static or self._is_kinematic:
            return Vector2D(0, 0)
        return gravity * self.mass * self._gravity_scale

    def _calculate_drag_force(self, air_density: float = 1.225) -> Vector2D:
        if self._is_being_held or self._is_static:
            return Vector2D(0, 0)
        
        speed = self.velocity.magnitude()
        if speed < 1e-6:
            return Vector2D(0, 0)

        drag_magnitude = 0.5 * self.drag_coefficient * air_density * (speed ** 2)
        return -self.velocity.normalized() * drag_magnitude

    def _calculate_friction_force(self, friction_coefficient: float = 0.1) -> Vector2D:
        if self._is_being_held or self._is_static:
            return Vector2D(0, 0)
        
        speed = self.velocity.magnitude()
        if speed < 1e-6:
            return Vector2D(0, 0)

        normal_force = self.mass * 9.8
        friction_magnitude = friction_coefficient * normal_force
        
        friction_magnitude = min(friction_magnitude, speed * self.mass)
        
        return -self.velocity.normalized() * friction_magnitude

    def update(
        self,
        dt: float,
        gravity: Vector2D,
        air_density: float = 1.225,
        friction_coefficient: float = 0.1
    ):
        current_time = time.time()
        
        if self._last_update_time is None:
            self._last_update_time = current_time

        if dt <= 0:
            dt = 0.016

        if self._is_being_held or self._is_static or self._is_kinematic:
            self._position_history.append({
                'x': self.position.x,
                'y': self.position.y,
                'timestamp': current_time
            })
            self._velocity_history.append({
                'x': self.velocity.x,
                'y': self.velocity.y,
                'timestamp': current_time
            })
            self._last_update_time = current_time
            return

        net_force = Vector2D(0, 0)

        net_force = net_force + self._calculate_gravity_force(gravity)
        net_force = net_force + self._calculate_drag_force(air_density)
        net_force = net_force + self._calculate_friction_force(friction_coefficient)

        active_forces = []
        for force in self._forces:
            if force.is_active(current_time):
                net_force = net_force + force.vector
                active_forces.append(force)
        self._forces = active_forces

        self.acceleration = net_force * self.inverse_mass

        self.velocity = self.velocity + self.acceleration * dt
        self.position = self.position + self.velocity * dt

        self._position_history.append({
            'x': self.position.x,
            'y': self.position.y,
            'timestamp': current_time
        })
        self._velocity_history.append({
            'x': self.velocity.x,
            'y': self.velocity.y,
            'timestamp': current_time
        })
        self._acceleration_history.append({
            'x': self.acceleration.x,
            'y': self.acceleration.y,
            'timestamp': current_time
        })

        self._last_update_time = current_time

    def get_average_velocity(self, window_size: int = 10) -> Vector2D:
        if len(self._velocity_history) < 1:
            return Vector2D(0, 0)

        recent = list(self._velocity_history)[-window_size:]
        avg_vx = sum(v['x'] for v in recent) / len(recent)
        avg_vy = sum(v['y'] for v in recent) / len(recent)

        return Vector2D(avg_vx, avg_vy)

    def get_average_acceleration(self, window_size: int = 10) -> Vector2D:
        if len(self._acceleration_history) < 1:
            return Vector2D(0, 0)

        recent = list(self._acceleration_history)[-window_size:]
        avg_ax = sum(a['x'] for a in recent) / len(recent)
        avg_ay = sum(a['y'] for a in recent) / len(recent)

        return Vector2D(avg_ax, avg_ay)

    def calculate_throw_power(self) -> Dict[str, Any]:
        velocity = self.get_average_velocity()
        acceleration = self.get_average_acceleration()
        
        speed = velocity.magnitude()
        accel_magnitude = acceleration.magnitude()
        
        power = speed * self.mass
        
        direction = velocity.normalized() if speed > 1e-6 else Vector2D(0, 0)
        
        return {
            'velocity': velocity.copy(),
            'acceleration': acceleration.copy(),
            'speed': speed,
            'power': power,
            'direction': direction,
            'angle': direction.angle_degrees()
        }

    def predict_trajectory(
        self,
        steps: int = 60,
        dt: float = 0.016,
        gravity: Vector2D = None,
        air_density: float = 1.225,
        friction_coefficient: float = 0.1
    ) -> List[Vector2D]:
        if gravity is None:
            gravity = Vector2D(0, 15.0)

        trajectory: List[Vector2D] = []
        
        sim_position = self.position.copy()
        sim_velocity = self.velocity.copy()
        
        trajectory.append(sim_position.copy())
        
        for _ in range(steps):
            if sim_velocity.magnitude() < 1e-6 and not self._is_being_held:
                break

            net_force = gravity * self.mass * self._gravity_scale
            
            speed = sim_velocity.magnitude()
            if speed > 1e-6:
                drag_magnitude = 0.5 * self.drag_coefficient * air_density * (speed ** 2)
                drag_force = -sim_velocity.normalized() * drag_magnitude
                net_force = net_force + drag_force

            acceleration = net_force * self.inverse_mass
            
            sim_velocity = sim_velocity + acceleration * dt
            sim_position = sim_position + sim_velocity * dt
            
            trajectory.append(sim_position.copy())

        return trajectory

    def check_bounds_collision(
        self,
        min_x: float = 0.0,
        max_x: float = 1.0,
        min_y: float = 0.0,
        max_y: float = 1.0
    ) -> CollisionInfo:
        if self.position.x < min_x + self.radius:
            return CollisionInfo(
                has_collision=True,
                normal=Vector2D(1, 0),
                penetration=min_x + self.radius - self.position.x
            )
        elif self.position.x > max_x - self.radius:
            return CollisionInfo(
                has_collision=True,
                normal=Vector2D(-1, 0),
                penetration=self.position.x - (max_x - self.radius)
            )
        
        if self.position.y < min_y + self.radius:
            return CollisionInfo(
                has_collision=True,
                normal=Vector2D(0, 1),
                penetration=min_y + self.radius - self.position.y
            )
        elif self.position.y > max_y - self.radius:
            return CollisionInfo(
                has_collision=True,
                normal=Vector2D(0, -1),
                penetration=self.position.y - (max_y - self.radius)
            )
        
        return CollisionInfo(
            has_collision=False,
            normal=Vector2D(0, 0),
            penetration=0.0
        )

    def resolve_bounds_collision(
        self,
        min_x: float = 0.0,
        max_x: float = 1.0,
        min_y: float = 0.0,
        max_y: float = 1.0
    ):
        collision = self.check_bounds_collision(min_x, max_x, min_y, max_y)
        
        if collision.has_collision:
            self.position = self.position + collision.normal * collision.penetration
            
            dot_product = self.velocity.dot(collision.normal)
            if dot_product < 0:
                self.velocity = self.velocity - collision.normal * (1 + self.restitution) * dot_product
                
                tangent = Vector2D(-collision.normal.y, collision.normal.x)
                tangent_velocity = tangent * self.velocity.dot(tangent)
                friction_impulse = tangent_velocity * self.friction
                self.velocity = self.velocity - friction_impulse

    def reset_history(self):
        self._position_history.clear()
        self._velocity_history.clear()
        self._acceleration_history.clear()

    def reset(self):
        self.position = Vector2D(0.5, 0.5)
        self.velocity = Vector2D(0, 0)
        self.acceleration = Vector2D(0, 0)
        self._forces.clear()
        self._is_being_held = False
        self._is_kinematic = False
        self._is_static = False
        self._last_update_time = None
        self.reset_history()
