import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from enum import Enum, auto

from src.physics import Vector2D


class EventType(Enum):
    GRAB_START = auto()
    GRAB_UPDATE = auto()
    GRAB_END = auto()
    
    THROW_START = auto()
    THROW_UPDATE = auto()
    THROW_COMPLETE = auto()
    
    COLLISION = auto()
    BOUNDARY_COLLISION = auto()
    
    TARGET_ENTER = auto()
    TARGET_EXIT = auto()
    TARGET_HIT = auto()
    
    PARTICLE_BURST = auto()
    PARTICLE_TRAIL = auto()
    
    GESTURE_RECOGNIZED = auto()
    ACTION_EXECUTED = auto()


@dataclass
class BaseEvent:
    event_type: EventType
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'event_type': self.event_type.name,
            'timestamp': self.timestamp,
            'source': self.source,
            'data': self.data
        }


@dataclass
class GrabEvent(BaseEvent):
    position: Vector2D = field(default_factory=lambda: Vector2D(0.5, 0.5))
    hand_id: int = 0
    
    def __init__(
        self,
        event_type: EventType,
        position: Vector2D,
        hand_id: int = 0,
        source: str = "gesture_recognizer",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.position = position
        self.hand_id = hand_id


@dataclass
class ThrowEvent(BaseEvent):
    start_position: Vector2D = field(default_factory=lambda: Vector2D(0.5, 0.5))
    velocity: Vector2D = field(default_factory=lambda: Vector2D(0, 0))
    throw_power: float = 0.0
    body_mass: float = 1.0
    
    def __init__(
        self,
        event_type: EventType,
        start_position: Vector2D,
        velocity: Vector2D,
        throw_power: float = 0.0,
        body_mass: float = 1.0,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.start_position = start_position
        self.velocity = velocity
        self.throw_power = throw_power
        self.body_mass = body_mass


@dataclass
class CollisionEvent(BaseEvent):
    position: Vector2D = field(default_factory=lambda: Vector2D(0.5, 0.5))
    normal: Vector2D = field(default_factory=lambda: Vector2D(0, 0))
    penetration: float = 0.0
    velocity_before: Vector2D = field(default_factory=lambda: Vector2D(0, 0))
    velocity_after: Vector2D = field(default_factory=lambda: Vector2D(0, 0))
    collision_type: str = "boundary"
    target_id: Optional[str] = None
    
    def __init__(
        self,
        event_type: EventType,
        position: Vector2D,
        normal: Vector2D,
        penetration: float = 0.0,
        velocity_before: Vector2D = None,
        velocity_after: Vector2D = None,
        collision_type: str = "boundary",
        target_id: Optional[str] = None,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.position = position
        self.normal = normal
        self.penetration = penetration
        self.velocity_before = velocity_before or Vector2D(0, 0)
        self.velocity_after = velocity_after or Vector2D(0, 0)
        self.collision_type = collision_type
        self.target_id = target_id


@dataclass
class TargetEvent(BaseEvent):
    target_name: str = ""
    target_id: str = ""
    position: Vector2D = field(default_factory=lambda: Vector2D(0.5, 0.5))
    hit_confidence: float = 0.0
    
    def __init__(
        self,
        event_type: EventType,
        target_name: str,
        target_id: str,
        position: Vector2D = None,
        hit_confidence: float = 0.0,
        source: str = "drag_handler",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.target_name = target_name
        self.target_id = target_id
        self.position = position or Vector2D(0.5, 0.5)
        self.hit_confidence = hit_confidence


@dataclass
class ParticleEvent(BaseEvent):
    position: Vector2D = field(default_factory=lambda: Vector2D(0.5, 0.5))
    velocity: Vector2D = field(default_factory=lambda: Vector2D(0, 0))
    color: tuple = (255, 255, 255)
    count: int = 10
    particle_type: str = "burst"
    
    def __init__(
        self,
        event_type: EventType,
        position: Vector2D,
        velocity: Vector2D = None,
        color: tuple = (255, 255, 255),
        count: int = 10,
        particle_type: str = "burst",
        source: str = "visual_effects",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.position = position
        self.velocity = velocity or Vector2D(0, 0)
        self.color = color
        self.count = count
        self.particle_type = particle_type


@dataclass
class GestureEvent(BaseEvent):
    gesture_type: str = ""
    confidence: float = 0.0
    hand_info: Any = None
    
    def __init__(
        self,
        event_type: EventType,
        gesture_type: str,
        confidence: float = 0.0,
        hand_info: Any = None,
        source: str = "gesture_recognizer",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.gesture_type = gesture_type
        self.confidence = confidence
        self.hand_info = hand_info


@dataclass
class ActionEvent(BaseEvent):
    action_type: str = ""
    success: bool = True
    message: str = ""
    
    def __init__(
        self,
        event_type: EventType,
        action_type: str,
        success: bool = True,
        message: str = "",
        source: str = "system_controller",
        data: Dict[str, Any] = None
    ):
        super().__init__(
            event_type=event_type,
            source=source,
            data=data or {}
        )
        self.action_type = action_type
        self.success = success
        self.message = message
