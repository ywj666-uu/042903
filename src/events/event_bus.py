import threading
from typing import Dict, List, Callable, Any, Optional
from collections import defaultdict
from dataclasses import dataclass, field
import time

from .event_types import (
    EventType,
    BaseEvent,
    GrabEvent,
    ThrowEvent,
    CollisionEvent,
    TargetEvent,
    ParticleEvent,
    GestureEvent,
    ActionEvent
)


@dataclass
class EventSubscription:
    subscriber_id: str
    callback: Callable[[BaseEvent], None]
    priority: int = 0
    filter_event_types: Optional[List[EventType]] = None
    is_active: bool = True


class EventBus:
    _instance: Optional['EventBus'] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        
        self._subscriptions: Dict[EventType, List[EventSubscription]] = defaultdict(list)
        self._global_subscriptions: List[EventSubscription] = []
        self._event_history: List[BaseEvent] = []
        self._max_history_size: int = 1000
        self._next_subscriber_id: int = 1
        self._publish_lock: threading.Lock = threading.Lock()
        self._initialized = True

    def subscribe(
        self,
        callback: Callable[[BaseEvent], None],
        event_types: Optional[List[EventType]] = None,
        priority: int = 0
    ) -> str:
        subscriber_id = f"sub_{self._next_subscriber_id}"
        self._next_subscriber_id += 1

        subscription = EventSubscription(
            subscriber_id=subscriber_id,
            callback=callback,
            priority=priority,
            filter_event_types=event_types,
            is_active=True
        )

        if event_types is None or len(event_types) == 0:
            self._global_subscriptions.append(subscription)
            self._global_subscriptions.sort(key=lambda s: s.priority, reverse=True)
        else:
            for event_type in event_types:
                self._subscriptions[event_type].append(subscription)
                self._subscriptions[event_type].sort(key=lambda s: s.priority, reverse=True)

        return subscriber_id

    def unsubscribe(self, subscriber_id: str) -> bool:
        for event_type, subscriptions in self._subscriptions.items():
            for i, sub in enumerate(subscriptions):
                if sub.subscriber_id == subscriber_id:
                    sub.is_active = False
                    subscriptions.pop(i)
                    return True

        for i, sub in enumerate(self._global_subscriptions):
            if sub.subscriber_id == subscriber_id:
                sub.is_active = False
                self._global_subscriptions.pop(i)
                return True

        return False

    def publish(self, event: BaseEvent) -> int:
        with self._publish_lock:
            self._event_history.append(event)
            if len(self._event_history) > self._max_history_size:
                self._event_history.pop(0)

        handlers_called = 0

        global_subs = [s for s in self._global_subscriptions if s.is_active]
        for subscription in global_subs:
            try:
                subscription.callback(event)
                handlers_called += 1
            except Exception as e:
                print(f"[EventBus] Error in global subscriber {subscription.subscriber_id}: {e}")

        if event.event_type in self._subscriptions:
            type_subs = [s for s in self._subscriptions[event.event_type] if s.is_active]
            for subscription in type_subs:
                try:
                    subscription.callback(event)
                    handlers_called += 1
                except Exception as e:
                    print(f"[EventBus] Error in subscriber {subscription.subscriber_id}: {e}")

        return handlers_called

    def publish_grab_start(
        self,
        position: 'Vector2D',
        hand_id: int = 0,
        source: str = "gesture_recognizer",
        data: Dict[str, Any] = None
    ) -> GrabEvent:
        event = GrabEvent(
            event_type=EventType.GRAB_START,
            position=position,
            hand_id=hand_id,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_grab_update(
        self,
        position: 'Vector2D',
        hand_id: int = 0,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ) -> GrabEvent:
        event = GrabEvent(
            event_type=EventType.GRAB_UPDATE,
            position=position,
            hand_id=hand_id,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_grab_end(
        self,
        position: 'Vector2D',
        hand_id: int = 0,
        source: str = "gesture_recognizer",
        data: Dict[str, Any] = None
    ) -> GrabEvent:
        event = GrabEvent(
            event_type=EventType.GRAB_END,
            position=position,
            hand_id=hand_id,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_throw_start(
        self,
        start_position: 'Vector2D',
        velocity: 'Vector2D',
        throw_power: float = 0.0,
        body_mass: float = 1.0,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ) -> ThrowEvent:
        event = ThrowEvent(
            event_type=EventType.THROW_START,
            start_position=start_position,
            velocity=velocity,
            throw_power=throw_power,
            body_mass=body_mass,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_throw_complete(
        self,
        start_position: 'Vector2D',
        velocity: 'Vector2D',
        throw_power: float = 0.0,
        body_mass: float = 1.0,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ) -> ThrowEvent:
        event = ThrowEvent(
            event_type=EventType.THROW_COMPLETE,
            start_position=start_position,
            velocity=velocity,
            throw_power=throw_power,
            body_mass=body_mass,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_collision(
        self,
        position: 'Vector2D',
        normal: 'Vector2D',
        penetration: float = 0.0,
        velocity_before: 'Vector2D' = None,
        velocity_after: 'Vector2D' = None,
        collision_type: str = "boundary",
        target_id: Optional[str] = None,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ) -> CollisionEvent:
        event = CollisionEvent(
            event_type=EventType.COLLISION,
            position=position,
            normal=normal,
            penetration=penetration,
            velocity_before=velocity_before,
            velocity_after=velocity_after,
            collision_type=collision_type,
            target_id=target_id,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_boundary_collision(
        self,
        position: 'Vector2D',
        normal: 'Vector2D',
        penetration: float = 0.0,
        velocity_before: 'Vector2D' = None,
        velocity_after: 'Vector2D' = None,
        source: str = "physics_engine",
        data: Dict[str, Any] = None
    ) -> CollisionEvent:
        event = CollisionEvent(
            event_type=EventType.BOUNDARY_COLLISION,
            position=position,
            normal=normal,
            penetration=penetration,
            velocity_before=velocity_before,
            velocity_after=velocity_after,
            collision_type="boundary",
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_target_enter(
        self,
        target_name: str,
        target_id: str,
        position: 'Vector2D',
        hit_confidence: float = 0.5,
        source: str = "drag_handler",
        data: Dict[str, Any] = None
    ) -> TargetEvent:
        event = TargetEvent(
            event_type=EventType.TARGET_ENTER,
            target_name=target_name,
            target_id=target_id,
            position=position,
            hit_confidence=hit_confidence,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_target_exit(
        self,
        target_name: str,
        target_id: str,
        position: 'Vector2D',
        source: str = "drag_handler",
        data: Dict[str, Any] = None
    ) -> TargetEvent:
        event = TargetEvent(
            event_type=EventType.TARGET_EXIT,
            target_name=target_name,
            target_id=target_id,
            position=position,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_target_hit(
        self,
        target_name: str,
        target_id: str,
        position: 'Vector2D',
        hit_confidence: float = 1.0,
        source: str = "drag_handler",
        data: Dict[str, Any] = None
    ) -> TargetEvent:
        event = TargetEvent(
            event_type=EventType.TARGET_HIT,
            target_name=target_name,
            target_id=target_id,
            position=position,
            hit_confidence=hit_confidence,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_particle_burst(
        self,
        position: 'Vector2D',
        velocity: 'Vector2D' = None,
        color: tuple = (255, 255, 255),
        count: int = 15,
        source: str = "visual_effects",
        data: Dict[str, Any] = None
    ) -> ParticleEvent:
        event = ParticleEvent(
            event_type=EventType.PARTICLE_BURST,
            position=position,
            velocity=velocity,
            color=color,
            count=count,
            particle_type="burst",
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_particle_trail(
        self,
        position: 'Vector2D',
        velocity: 'Vector2D' = None,
        color: tuple = (255, 255, 0),
        count: int = 2,
        source: str = "visual_effects",
        data: Dict[str, Any] = None
    ) -> ParticleEvent:
        event = ParticleEvent(
            event_type=EventType.PARTICLE_TRAIL,
            position=position,
            velocity=velocity,
            color=color,
            count=count,
            particle_type="trail",
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_gesture_recognized(
        self,
        gesture_type: str,
        confidence: float = 0.0,
        hand_info: Any = None,
        source: str = "gesture_recognizer",
        data: Dict[str, Any] = None
    ) -> GestureEvent:
        event = GestureEvent(
            event_type=EventType.GESTURE_RECOGNIZED,
            gesture_type=gesture_type,
            confidence=confidence,
            hand_info=hand_info,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def publish_action_executed(
        self,
        action_type: str,
        success: bool = True,
        message: str = "",
        source: str = "system_controller",
        data: Dict[str, Any] = None
    ) -> ActionEvent:
        event = ActionEvent(
            event_type=EventType.ACTION_EXECUTED,
            action_type=action_type,
            success=success,
            message=message,
            source=source,
            data=data
        )
        self.publish(event)
        return event

    def get_recent_events(
        self,
        event_type: Optional[EventType] = None,
        limit: int = 100
    ) -> List[BaseEvent]:
        if event_type is None:
            return list(self._event_history[-limit:])
        
        return [
            e for e in self._event_history
            if e.event_type == event_type
        ][-limit:]

    def clear_history(self):
        with self._publish_lock:
            self._event_history.clear()

    def reset(self):
        self._subscriptions.clear()
        self._global_subscriptions.clear()
        self._event_history.clear()
        self._next_subscriber_id = 1


def get_event_bus() -> EventBus:
    return EventBus()
