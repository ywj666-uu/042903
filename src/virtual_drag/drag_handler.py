import time
import os
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque

from src.physics import Vector2D
from src.controller import SystemController
from ..events import (
    EventType,
    BaseEvent,
    GrabEvent,
    ThrowEvent,
    CollisionEvent,
    TargetEvent,
    get_event_bus
)


@dataclass
class TargetFolder:
    name: str
    path: str
    screen_region: Dict[str, float]
    color: Tuple[int, int, int] = (255, 0, 0)
    highlight_color: Tuple[int, int, int] = (255, 255, 100)
    is_highlighted: bool = False
    highlight_intensity: float = 0.0
    target_id: str = ""


@dataclass
class DragHandlerState:
    active_target: Optional[TargetFolder] = None
    last_target: Optional[TargetFolder] = None
    is_in_target: bool = False
    target_enter_time: float = 0.0
    target_exit_time: float = 0.0
    successful_drops: int = 0
    failed_drops: int = 0


class DragHandler:
    def __init__(
        self,
        system_controller: SystemController,
        min_x: float = 0.0,
        max_x: float = 1.0,
        min_y: float = 0.0,
        max_y: float = 1.0
    ):
        self.system_controller = system_controller
        self.event_bus = get_event_bus()

        self._target_folders: Dict[str, TargetFolder] = {}
        self._target_list: List[TargetFolder] = []

        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y

        self.state = DragHandlerState()

        self._subscriber_ids: List[str] = []
        self._subscribe_to_events()

        self._last_position: Optional[Vector2D] = None

    def _subscribe_to_events(self):
        sub1 = self.event_bus.subscribe(
            callback=self._on_grab_update,
            event_types=[EventType.GRAB_UPDATE]
        )
        self._subscriber_ids.append(sub1)

        sub2 = self.event_bus.subscribe(
            callback=self._on_throw_complete,
            event_types=[EventType.THROW_COMPLETE]
        )
        self._subscriber_ids.append(sub2)

        sub3 = self.event_bus.subscribe(
            callback=self._on_boundary_collision,
            event_types=[EventType.BOUNDARY_COLLISION]
        )
        self._subscriber_ids.append(sub3)

    def unsubscribe(self):
        for sub_id in self._subscriber_ids:
            self.event_bus.unsubscribe(sub_id)
        self._subscriber_ids.clear()

    def add_target_folder(
        self,
        name: str,
        path: str,
        screen_region: Dict[str, float],
        color: Tuple[int, int, int] = (255, 0, 0),
        highlight_color: Tuple[int, int, int] = (255, 255, 100)
    ) -> bool:
        expanded_path = os.path.expandvars(path)
        if not os.path.exists(expanded_path):
            try:
                os.makedirs(expanded_path)
            except Exception as e:
                print(f"[DragHandler] Failed to create folder {path}: {e}")
                return False

        target_id = f"target_{len(self._target_list)}"
        target = TargetFolder(
            name=name,
            path=expanded_path,
            screen_region=screen_region,
            color=color,
            highlight_color=highlight_color,
            target_id=target_id
        )

        self._target_folders[target_id] = target
        self._target_list.append(target)

        return True

    def set_target_folders(self, folders: List[Dict[str, Any]]):
        self._target_folders.clear()
        self._target_list.clear()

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

    def get_target_folders(self) -> List[TargetFolder]:
        return self._target_list.copy()

    def get_target_by_id(self, target_id: str) -> Optional[TargetFolder]:
        return self._target_folders.get(target_id)

    def _on_grab_update(self, event: BaseEvent):
        if not isinstance(event, GrabEvent):
            return

        position = event.position
        self._last_position = position.copy()

        current_target = self._check_in_target_region(position)

        if current_target is not None:
            if self.state.active_target != current_target:
                if self.state.active_target is not None:
                    self._handle_target_exit(self.state.active_target, position)

                self._handle_target_enter(current_target, position)
                self.state.active_target = current_target
                self.state.is_in_target = True
            else:
                current_target.highlight_intensity = min(1.0, current_target.highlight_intensity + 0.1)
                current_target.is_highlighted = True
        else:
            if self.state.active_target is not None:
                self._handle_target_exit(self.state.active_target, position)
                self.state.active_target = None
                self.state.is_in_target = False

        for target in self._target_list:
            if target != self.state.active_target:
                target.highlight_intensity = max(0.0, target.highlight_intensity - 0.05)
                target.is_highlighted = target.highlight_intensity > 0.01

    def _on_throw_complete(self, event: BaseEvent):
        if not isinstance(event, ThrowEvent):
            return

        if self.state.active_target is not None:
            self._handle_successful_drop(self.state.active_target, event)
        else:
            if self._last_position is not None:
                nearby_target = self._find_nearest_target(self._last_position)
                if nearby_target and self._is_near_target(self._last_position, nearby_target, threshold=0.15):
                    self._handle_successful_drop(nearby_target, event)
                else:
                    self._handle_failed_drop(event)
            else:
                self._handle_failed_drop(event)

    def _on_boundary_collision(self, event: BaseEvent):
        if not isinstance(event, CollisionEvent):
            return

        print(f"[DragHandler] Boundary collision at ({event.position.x:.3f}, {event.position.y:.3f})")

    def _check_in_target_region(self, position: Vector2D) -> Optional[TargetFolder]:
        for target in self._target_list:
            region = target.screen_region
            rx = region.get('x', 0.7)
            ry = region.get('y', 0.1)
            rw = region.get('width', 0.2)
            rh = region.get('height', 0.2)

            if rx <= position.x <= rx + rw and ry <= position.y <= ry + rh:
                return target

        return None

    def _find_nearest_target(self, position: Vector2D) -> Optional[TargetFolder]:
        if not self._target_list:
            return None

        nearest_target = None
        min_distance = float('inf')

        for target in self._target_list:
            region = target.screen_region
            cx = region.get('x', 0.7) + region.get('width', 0.2) / 2
            cy = region.get('y', 0.1) + region.get('height', 0.2) / 2
            center = Vector2D(cx, cy)

            distance = position.distance_to(center)
            if distance < min_distance:
                min_distance = distance
                nearest_target = target

        return nearest_target

    def _is_near_target(self, position: Vector2D, target: TargetFolder, threshold: float = 0.15) -> bool:
        region = target.screen_region
        cx = region.get('x', 0.7) + region.get('width', 0.2) / 2
        cy = region.get('y', 0.1) + region.get('height', 0.2) / 2
        center = Vector2D(cx, cy)

        return position.distance_to(center) < threshold

    def _handle_target_enter(self, target: TargetFolder, position: Vector2D):
        self.state.target_enter_time = time.time()
        target.is_highlighted = True
        target.highlight_intensity = 0.5

        self.event_bus.publish_target_enter(
            target_name=target.name,
            target_id=target.target_id,
            position=position,
            hit_confidence=0.5,
            source="drag_handler"
        )

        print(f"[DragHandler] Entered target: {target.name}")

    def _handle_target_exit(self, target: TargetFolder, position: Vector2D):
        self.state.target_exit_time = time.time()
        target.is_highlighted = False
        target.highlight_intensity = 0.0

        self.event_bus.publish_target_exit(
            target_name=target.name,
            target_id=target.target_id,
            position=position,
            source="drag_handler"
        )

        print(f"[DragHandler] Exited target: {target.name}")

    def _handle_successful_drop(self, target: TargetFolder, event: ThrowEvent):
        self.state.successful_drops += 1
        self.state.last_target = target

        self.event_bus.publish_target_hit(
            target_name=target.name,
            target_id=target.target_id,
            position=event.start_position,
            hit_confidence=1.0,
            source="drag_handler"
        )

        self._execute_file_operation(target, event)

        print(f"[DragHandler] Successful drop into: {target.name}")
        print(f"   - Path: {target.path}")
        print(f"   - Throw power: {event.throw_power:.2f}")

    def _handle_failed_drop(self, event: ThrowEvent):
        self.state.failed_drops += 1

        print(f"[DragHandler] Failed drop - no target hit")
        print(f"   - Throw power: {event.throw_power:.2f}")

    def _execute_file_operation(self, target: TargetFolder, event: ThrowEvent):
        print(f"[DragHandler] Executing file operation to: {target.path}")

        self.event_bus.publish_action_executed(
            action_type="file_move",
            success=True,
            message=f"File moved to {target.name}",
            source="drag_handler",
            data={
                'target_path': target.path,
                'target_name': target.name,
                'throw_power': event.throw_power,
                'velocity': (event.velocity.x, event.velocity.y)
            }
        )

    def get_state(self) -> DragHandlerState:
        return self.state

    def get_active_target(self) -> Optional[TargetFolder]:
        return self.state.active_target

    def is_in_target(self) -> bool:
        return self.state.is_in_target

    def get_statistics(self) -> Dict[str, Any]:
        return {
            'successful_drops': self.state.successful_drops,
            'failed_drops': self.state.failed_drops,
            'total_drops': self.state.successful_drops + self.state.failed_drops,
            'active_target': self.state.active_target.name if self.state.active_target else None,
            'is_in_target': self.state.is_in_target
        }

    def reset(self):
        self.state = DragHandlerState()
        for target in self._target_list:
            target.is_highlighted = False
            target.highlight_intensity = 0.0
        self._last_position = None
        print("[DragHandler] Reset complete")
