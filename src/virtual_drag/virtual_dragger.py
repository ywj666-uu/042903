import time
import os
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import numpy as np

from src.hand_tracking import HandDetector, HandInfo, HandLandmark
from src.gesture import GestureResult, GestureRecognizer
from src.controller import SystemController


@dataclass
class DragTarget:
    name: str
    path: str
    screen_region: Dict[str, float]
    color: Tuple[int, int, int] = (255, 0, 0)


@dataclass
class DragState:
    is_dragging: bool = False
    start_position: Optional[Tuple[float, float, float]] = None
    current_position: Optional[Tuple[float, float, float]] = None
    velocity: Optional[Tuple[float, float, float]] = None
    drag_start_time: float = 0.0
    target_folder: Optional[DragTarget] = None
    gesture_triggered: bool = False


@dataclass
class DropResult:
    success: bool
    target_folder: Optional[DragTarget]
    drop_position: Tuple[float, float]
    velocity: Optional[Tuple[float, float, float]]
    message: str = ""


class VirtualDragger:
    def __init__(
        self,
        system_controller: SystemController,
        drag_threshold: float = 0.1,
        release_threshold: float = 0.15,
        history_size: int = 60
    ):
        self.system_controller = system_controller
        self.drag_threshold = drag_threshold
        self.release_threshold = release_threshold

        self._history_size = history_size
        self._position_history: deque = deque(maxlen=history_size)
        self._velocity_history: deque = deque(maxlen=history_size)

        self._drag_state = DragState()
        self._target_folders: List[DragTarget] = []

    def add_target_folder(self, name: str, path: str, screen_region: Dict[str, float], 
                          color: Tuple[int, int, int] = (255, 0, 0)) -> bool:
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
            color=color
        )
        self._target_folders.append(target)
        return True

    def set_target_folders(self, folders: List[Dict[str, Any]]):
        self._target_folders.clear()
        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255)
        ]
        
        for i, folder in enumerate(folders):
            color = colors[i % len(colors)]
            self.add_target_folder(
                name=folder.get('name', f'Folder_{i}'),
                path=folder.get('path', ''),
                screen_region=folder.get('screen_region', {'x': 0.7, 'y': 0.1 * i, 'width': 0.2, 'height': 0.2}),
                color=color
            )

    def get_target_folders(self) -> List[DragTarget]:
        return self._target_folders.copy()

    def _update_position_history(self, x: float, y: float, z: float):
        timestamp = time.time()
        self._position_history.append({
            'x': x,
            'y': y,
            'z': z,
            'timestamp': timestamp
        })

        if len(self._position_history) >= 2:
            current = self._position_history[-1]
            previous = self._position_history[-2]
            dt = current['timestamp'] - previous['timestamp']
            
            if dt > 0:
                vx = (current['x'] - previous['x']) / dt
                vy = (current['y'] - previous['y']) / dt
                vz = (current['z'] - previous['z']) / dt
                
                self._velocity_history.append({
                    'vx': vx,
                    'vy': vy,
                    'vz': vz,
                    'timestamp': timestamp
                })

    def _get_average_velocity(self, window_size: int = 10) -> Optional[Tuple[float, float, float]]:
        if len(self._velocity_history) < 1:
            return None

        recent = list(self._velocity_history)[-window_size:]
        avg_vx = sum(v['vx'] for v in recent) / len(recent)
        avg_vy = sum(v['vy'] for v in recent) / len(recent)
        avg_vz = sum(v['vz'] for v in recent) / len(recent)

        return (avg_vx, avg_vy, avg_vz)

    def _get_speed_magnitude(self) -> float:
        velocity = self._get_average_velocity()
        if velocity is None:
            return 0.0
        vx, vy, vz = velocity
        return np.sqrt(vx**2 + vy**2 + vz**2)

    def _check_in_target_region(self, x: float, y: float) -> Optional[DragTarget]:
        for target in self._target_folders:
            region = target.screen_region
            rx = region.get('x', 0.7)
            ry = region.get('y', 0.1)
            rw = region.get('width', 0.2)
            rh = region.get('height', 0.2)

            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return target

        return None

    def start_drag(self, x: float, y: float, z: float = 0.0):
        self._drag_state.is_dragging = True
        self._drag_state.start_position = (x, y, z)
        self._drag_state.current_position = (x, y, z)
        self._drag_state.drag_start_time = time.time()
        self._drag_state.gesture_triggered = True
        self._update_position_history(x, y, z)

    def update_drag(self, x: float, y: float, z: float = 0.0) -> Optional[DragTarget]:
        if not self._drag_state.is_dragging:
            return None

        self._drag_state.current_position = (x, y, z)
        self._update_position_history(x, y, z)

        velocity = self._get_average_velocity()
        if velocity:
            self._drag_state.velocity = velocity

        target = self._check_in_target_region(x, y)
        if target:
            self._drag_state.target_folder = target

        return target

    def release_drag(self, x: float, y: float, z: float = 0.0) -> DropResult:
        if not self._drag_state.is_dragging:
            return DropResult(
                success=False,
                target_folder=None,
                drop_position=(x, y),
                velocity=None,
                message="Not currently dragging"
            )

        target = self._drag_state.target_folder
        velocity = self._drag_state.velocity or self._get_average_velocity()

        if target is None:
            target = self._check_in_target_region(x, y)

        if target:
            self._drag_state.is_dragging = False
            self._drag_state.start_position = None
            self._drag_state.target_folder = None

            return DropResult(
                success=True,
                target_folder=target,
                drop_position=(x, y),
                velocity=velocity,
                message=f"Successfully dropped into {target.name}"
            )
        else:
            self._drag_state.is_dragging = False
            self._drag_state.start_position = None
            self._drag_state.target_folder = None

            return DropResult(
                success=False,
                target_folder=None,
                drop_position=(x, y),
                velocity=velocity,
                message="Dropped outside target regions"
            )

    def is_dragging(self) -> bool:
        return self._drag_state.is_dragging

    def get_drag_state(self) -> DragState:
        return self._drag_state

    def process_gesture_for_drag(self, gesture_result: GestureResult) -> Optional[DropResult]:
        gesture_type = gesture_result.gesture_type
        hand_info = gesture_result.hand_info

        palm_center = HandDetector.get_palm_center(hand_info)
        x, y, z = palm_center.x, palm_center.y, palm_center.z

        if gesture_type == 'fist':
            if not self._drag_state.is_dragging:
                self.start_drag(x, y, z)
                return None

        elif gesture_type == 'open_palm':
            if self._drag_state.is_dragging:
                return self.release_drag(x, y, z)

        elif gesture_type == 'pinch_index_thumb':
            if not self._drag_state.is_dragging:
                self.start_drag(x, y, z)
                return None
            else:
                target = self.update_drag(x, y, z)
                return None

        if self._drag_state.is_dragging:
            self.update_drag(x, y, z)

        return None

    def draw_target_regions(self, frame, screen_width: int = 640, screen_height: int = 480):
        import cv2

        for target in self._target_folders:
            region = target.screen_region
            rx = int(region.get('x', 0.7) * screen_width)
            ry = int(region.get('y', 0.1) * screen_height)
            rw = int(region.get('width', 0.2) * screen_width)
            rh = int(region.get('height', 0.2) * screen_height)

            color = target.color

            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 2)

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

            if self._drag_state.is_dragging and self._drag_state.target_folder == target:
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, -1)
                overlay = frame.copy()
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        return frame

    def draw_drag_indicator(self, frame, screen_width: int = 640, screen_height: int = 480):
        import cv2

        if self._drag_state.is_dragging and self._drag_state.current_position:
            x, y, z = self._drag_state.current_position
            screen_x = int(x * screen_width)
            screen_y = int(y * screen_height)

            cv2.circle(frame, (screen_x, screen_y), 15, (0, 255, 255), 2)
            cv2.circle(frame, (screen_x, screen_y), 8, (0, 255, 255), -1)

            if self._drag_state.velocity:
                vx, vy, vz = self._drag_state.velocity
                arrow_length = 30
                end_x = int(screen_x + vx * arrow_length)
                end_y = int(screen_y + vy * arrow_length)
                cv2.arrowedLine(frame, (screen_x, screen_y), (end_x, end_y), (0, 255, 255), 2)

            if self._drag_state.target_folder:
                cv2.putText(
                    frame,
                    f"Target: {self._drag_state.target_folder.name}",
                    (10, screen_height - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

        return frame

    def reset(self):
        self._drag_state = DragState()
        self._position_history.clear()
        self._velocity_history.clear()
