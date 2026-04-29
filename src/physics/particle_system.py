import time
import random
import math
from typing import List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

from .vector2d import Vector2D


@dataclass
class Particle:
    position: Vector2D
    velocity: Vector2D
    acceleration: Vector2D
    color: Tuple[int, int, int]
    size: float
    initial_size: float
    life: float
    max_life: float
    opacity: float
    initial_opacity: float = 1.0

    def update(self, dt: float, gravity: Vector2D, air_density: float = 1.225) -> bool:
        self.velocity = self.velocity + self.acceleration * dt
        self.velocity = self.velocity + gravity * dt
        
        speed = self.velocity.magnitude()
        if speed > 1e-6:
            drag_factor = 0.05 * air_density * (speed ** 2)
            drag = -self.velocity.normalized() * drag_factor
            self.velocity = self.velocity + drag * dt
        
        self.position = self.position + self.velocity * dt
        
        self.life -= dt
        
        life_ratio = self.life / self.max_life
        self.opacity = self.initial_opacity * life_ratio
        self.size = self.initial_size * (0.2 + 0.8 * life_ratio)
        
        return self.life > 0

    def is_alive(self) -> bool:
        return self.life > 0


class ParticleSystem:
    def __init__(
        self,
        max_particles: int = 500,
        gravity: Vector2D = None
    ):
        self.max_particles = max_particles
        self.gravity = gravity if gravity is not None else Vector2D(0, 5.0)
        self._particles: List[Particle] = []
        self._emitters: List['ParticleEmitter'] = []

    def spawn_particle(
        self,
        position: Vector2D,
        velocity: Vector2D = None,
        acceleration: Vector2D = None,
        color: Tuple[int, int, int] = (255, 255, 255),
        size: float = 3.0,
        life: float = 1.0,
        opacity: float = 1.0
    ):
        if len(self._particles) >= self.max_particles:
            self._particles.pop(0)
        
        particle = Particle(
            position=position.copy(),
            velocity=velocity.copy() if velocity else Vector2D(0, 0),
            acceleration=acceleration.copy() if acceleration else Vector2D(0, 0),
            color=color,
            size=size,
            initial_size=size,
            life=life,
            max_life=life,
            opacity=opacity,
            initial_opacity=opacity
        )
        
        self._particles.append(particle)

    def spawn_burst(
        self,
        position: Vector2D,
        count: int = 20,
        speed_min: float = 0.1,
        speed_max: float = 0.5,
        color: Tuple[int, int, int] = (255, 255, 255),
        size_min: float = 2.0,
        size_max: float = 6.0,
        life_min: float = 0.5,
        life_max: float = 2.0,
        spread_angle: float = math.pi * 2
    ):
        for _ in range(count):
            angle = random.random() * spread_angle - spread_angle / 2
            speed = random.uniform(speed_min, speed_max)
            velocity = Vector2D.from_angle(angle, speed)
            
            size = random.uniform(size_min, size_max)
            life = random.uniform(life_min, life_max)
            
            self.spawn_particle(
                position=position,
                velocity=velocity,
                color=color,
                size=size,
                life=life
            )

    def spawn_circular_burst(
        self,
        position: Vector2D,
        count: int = 30,
        speed: float = 0.3,
        color: Tuple[int, int, int] = (255, 255, 255),
        size: float = 4.0,
        life: float = 1.0
    ):
        for i in range(count):
            angle = (i / count) * math.pi * 2
            velocity = Vector2D.from_angle(angle, speed)
            
            self.spawn_particle(
                position=position,
                velocity=velocity,
                color=color,
                size=size,
                life=life
            )

    def spawn_impact(
        self,
        position: Vector2D,
        velocity: Vector2D,
        count: int = 15,
        color: Tuple[int, int, int] = (255, 200, 100)
    ):
        speed = velocity.magnitude()
        
        for _ in range(count):
            angle = velocity.angle() + random.uniform(-math.pi / 4, math.pi / 4)
            particle_speed = random.uniform(speed * 0.3, speed * 0.8)
            
            self.spawn_particle(
                position=position,
                velocity=Vector2D.from_angle(angle, particle_speed),
                color=color,
                size=random.uniform(2, 5),
                life=random.uniform(0.3, 0.8)
            )

    def spawn_trail(
        self,
        position: Vector2D,
        velocity: Vector2D,
        color: Tuple[int, int, int] = (255, 255, 0),
        density: int = 1
    ):
        for _ in range(density):
            offset = Vector2D(
                random.uniform(-0.005, 0.005),
                random.uniform(-0.005, 0.005)
            )
            
            trail_velocity = -velocity * 0.3 + Vector2D(
                random.uniform(-0.02, 0.02),
                random.uniform(-0.02, 0.02)
            )
            
            self.spawn_particle(
                position=position + offset,
                velocity=trail_velocity,
                color=color,
                size=random.uniform(1, 3),
                life=random.uniform(0.2, 0.5),
                opacity=0.7
            )

    def add_emitter(
        self,
        position: Vector2D,
        rate: float = 10.0,
        velocity_range: Tuple[float, float] = (0.05, 0.15),
        color: Tuple[int, int, int] = (255, 255, 255),
        size_range: Tuple[float, float] = (1, 3),
        life_range: Tuple[float, float] = (0.5, 1.5),
        angle: float = -math.pi / 2,
        spread: float = math.pi / 4,
        duration: float = 5.0
    ) -> 'ParticleEmitter':
        emitter = ParticleEmitter(
            position=position,
            rate=rate,
            velocity_range=velocity_range,
            color=color,
            size_range=size_range,
            life_range=life_range,
            angle=angle,
            spread=spread,
            duration=duration
        )
        self._emitters.append(emitter)
        return emitter

    def update(self, dt: float = None):
        if dt is None:
            dt = 0.016
        
        for emitter in self._emitters[:]:
            emitter.update(dt, self)
            if not emitter.is_active():
                self._emitters.remove(emitter)
        
        self._particles = [
            p for p in self._particles
            if p.update(dt, self.gravity)
        ]

    def get_particles(self) -> List[Particle]:
        return self._particles.copy()

    def get_active_count(self) -> int:
        return len(self._particles)

    def clear(self):
        self._particles.clear()
        self._emitters.clear()


class ParticleEmitter:
    def __init__(
        self,
        position: Vector2D,
        rate: float = 10.0,
        velocity_range: Tuple[float, float] = (0.05, 0.15),
        color: Tuple[int, int, int] = (255, 255, 255),
        size_range: Tuple[float, float] = (1, 3),
        life_range: Tuple[float, float] = (0.5, 1.5),
        angle: float = -math.pi / 2,
        spread: float = math.pi / 4,
        duration: float = 5.0
    ):
        self.position = position
        self.rate = rate
        self.velocity_range = velocity_range
        self.color = color
        self.size_range = size_range
        self.life_range = life_range
        self.angle = angle
        self.spread = spread
        self.duration = duration
        
        self._elapsed = 0.0
        self._accumulator = 0.0
        self._is_active = True

    def update(self, dt: float, particle_system: ParticleSystem):
        if not self._is_active:
            return
        
        self._elapsed += dt
        
        if self._elapsed >= self.duration:
            self._is_active = False
            return
        
        self._accumulator += dt
        
        spawn_interval = 1.0 / self.rate
        
        while self._accumulator >= spawn_interval:
            self._accumulator -= spawn_interval
            
            angle = self.angle + random.uniform(-self.spread / 2, self.spread / 2)
            speed = random.uniform(self.velocity_range[0], self.velocity_range[1])
            velocity = Vector2D.from_angle(angle, speed)
            
            particle_system.spawn_particle(
                position=self.position,
                velocity=velocity,
                color=self.color,
                size=random.uniform(self.size_range[0], self.size_range[1]),
                life=random.uniform(self.life_range[0], self.life_range[1])
            )

    def is_active(self) -> bool:
        return self._is_active

    def stop(self):
        self._is_active = False
