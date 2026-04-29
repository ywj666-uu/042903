import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from collections import deque

from .vector2d import Vector2D
from .rigid_body import VirtualRigidBody, CollisionInfo


@dataclass
class PhysicsConfig:
    gravity: Vector2D = field(default_factory=lambda: Vector2D(0, 15.0))
    air_density: float = 1.225
    friction_coefficient: float = 0.1
    min_x: float = 0.0
    max_x: float = 1.0
    min_y: float = 0.0
    max_y: float = 1.0
    fixed_dt: float = 0.016
    max_substeps: int = 4


class PhysicsWorld:
    def __init__(self, config: Optional[PhysicsConfig] = None):
        self.config = config if config is not None else PhysicsConfig()
        self._bodies: List[VirtualRigidBody] = []
        self._last_update_time: Optional[float] = None
        self._accumulator: float = 0.0

    def add_body(self, body: VirtualRigidBody):
        self._bodies.append(body)

    def remove_body(self, body: VirtualRigidBody):
        if body in self._bodies:
            self._bodies.remove(body)

    def clear_bodies(self):
        self._bodies.clear()

    def get_bodies(self) -> List[VirtualRigidBody]:
        return self._bodies.copy()

    def update(self, dt: Optional[float] = None):
        current_time = time.time()
        
        if self._last_update_time is None:
            self._last_update_time = current_time

        if dt is None:
            dt = current_time - self._last_update_time

        self._accumulator += dt

        substeps = 0
        while (self._accumulator >= self.config.fixed_dt and 
               substeps < self.config.max_substeps):
            self._fixed_update(self.config.fixed_dt)
            self._accumulator -= self.config.fixed_dt
            substeps += 1

        self._last_update_time = current_time

    def _fixed_update(self, dt: float):
        for body in self._bodies:
            body.update(
                dt=dt,
                gravity=self.config.gravity,
                air_density=self.config.air_density,
                friction_coefficient=self.config.friction_coefficient
            )

            body.resolve_bounds_collision(
                min_x=self.config.min_x,
                max_x=self.config.max_x,
                min_y=self.config.min_y,
                max_y=self.config.max_y
            )

        self._check_collisions()

    def _check_collisions(self):
        for i in range(len(self._bodies)):
            for j in range(i + 1, len(self._bodies)):
                body1 = self._bodies[i]
                body2 = self._bodies[j]

                if body1.is_static() and body2.is_static():
                    continue

                collision = self._check_body_collision(body1, body2)
                if collision.has_collision:
                    self._resolve_body_collision(body1, body2, collision)

    def _check_body_collision(
        self,
        body1: VirtualRigidBody,
        body2: VirtualRigidBody
    ) -> CollisionInfo:
        delta = body2.position - body1.position
        distance = delta.magnitude()
        min_distance = body1.radius + body2.radius

        if distance < min_distance:
            normal = delta.normalized() if distance > 1e-6 else Vector2D(0, -1)
            penetration = min_distance - distance
            return CollisionInfo(
                has_collision=True,
                normal=normal,
                penetration=penetration,
                other=body2
            )

        return CollisionInfo(
            has_collision=False,
            normal=Vector2D(0, 0),
            penetration=0.0
        )

    def _resolve_body_collision(
        self,
        body1: VirtualRigidBody,
        body2: VirtualRigidBody,
        collision: CollisionInfo
    ):
        normal = collision.normal
        penetration = collision.penetration

        total_inv_mass = body1.inverse_mass + body2.inverse_mass
        if total_inv_mass < 1e-9:
            return

        separation_ratio1 = body1.inverse_mass / total_inv_mass
        separation_ratio2 = body2.inverse_mass / total_inv_mass

        body1.position = body1.position - normal * penetration * separation_ratio1
        body2.position = body2.position + normal * penetration * separation_ratio2

        relative_velocity = body2.velocity - body1.velocity
        velocity_along_normal = relative_velocity.dot(normal)

        if velocity_along_normal > 0:
            return

        restitution = (body1.restitution + body2.restitution) / 2.0

        j = -(1 + restitution) * velocity_along_normal
        j = j / total_inv_mass

        impulse = normal * j

        if not body1.is_static():
            body1.velocity = body1.velocity - impulse * body1.inverse_mass
        if not body2.is_static():
            body2.velocity = body2.velocity + impulse * body2.inverse_mass

        tangent = Vector2D(-normal.y, normal.x)
        velocity_along_tangent = relative_velocity.dot(tangent)
        
        friction = (body1.friction + body2.friction) / 2.0
        friction_impulse = tangent * (-velocity_along_tangent * friction)
        
        if not body1.is_static():
            body1.velocity = body1.velocity - friction_impulse * body1.inverse_mass
        if not body2.is_static():
            body2.velocity = body2.velocity + friction_impulse * body2.inverse_mass

    def set_gravity(self, gravity: Vector2D):
        self.config.gravity = gravity

    def get_gravity(self) -> Vector2D:
        return self.config.gravity.copy()

    def set_bounds(self, min_x: float, max_x: float, min_y: float, max_y: float):
        self.config.min_x = min_x
        self.config.max_x = max_x
        self.config.min_y = min_y
        self.config.max_y = max_y

    def get_bounds(self) -> Dict[str, float]:
        return {
            'min_x': self.config.min_x,
            'max_x': self.config.max_x,
            'min_y': self.config.min_y,
            'max_y': self.config.max_y
        }

    def reset(self):
        self.clear_bodies()
        self._last_update_time = None
        self._accumulator = 0.0
