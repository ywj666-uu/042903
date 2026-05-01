import time
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque

from src.hand_tracking import HandDetector, HandInfo, HandLandmark


@dataclass
class GestureResult:
    gesture_type: str
    confidence: float
    hand_info: HandInfo
    timestamp: float = field(default_factory=time.time)
    additional_data: Dict[str, Any] = field(default_factory=dict)


class GestureRecognizer:
    PINCH_GESTURES = [
        'pinch_index_thumb',
        'pinch_middle_thumb',
        'pinch_ring_thumb',
        'pinch_pinky_thumb'
    ]

    SWIPE_GESTURES = [
        'swipe_left',
        'swipe_right',
        'swipe_up',
        'swipe_down'
    ]

    FINGER_GESTURES = [
        'fist',
        'open_palm',
        'pointing_index',
        'thumbs_up',
        'thumbs_down'
    ]

    ORIENTATION_GESTURES = [
        'palm_flipped'
    ]

    def __init__(
        self,
        pinch_threshold: float = 0.05,
        swipe_threshold: float = 0.3,
        gesture_cooldown: float = 1.0,
        hold_duration: float = 0.5,
        history_size: int = 30
    ):
        self.pinch_threshold = pinch_threshold
        self.swipe_threshold = swipe_threshold
        self.gesture_cooldown = gesture_cooldown
        self.hold_duration = hold_duration

        self._history_size = history_size
        self._palm_history: deque = deque(maxlen=history_size)
        self._finger_history: deque = deque(maxlen=history_size)
        self._last_gesture_time: Dict[str, float] = {}
        self._current_gesture_start: Optional[Dict[str, Any]] = None

    def reset(self):
        self._palm_history.clear()
        self._finger_history.clear()
        self._last_gesture_time.clear()
        self._current_gesture_start = None

    def _is_gesture_on_cooldown(self, gesture_type: str) -> bool:
        if gesture_type not in self._last_gesture_time:
            return False
        return time.time() - self._last_gesture_time[gesture_type] < self.gesture_cooldown

    def _update_gesture_time(self, gesture_type: str):
        self._last_gesture_time[gesture_type] = time.time()

    def detect_pinch(self, hand_info: HandInfo) -> Optional[GestureResult]:
        finger_tips = HandDetector.get_finger_tips(hand_info)
        thumb_tip = finger_tips['thumb']

        finger_map = {
            'index': 'pinch_index_thumb',
            'middle': 'pinch_middle_thumb',
            'ring': 'pinch_ring_thumb',
            'pinky': 'pinch_pinky_thumb'
        }

        for finger, gesture_type in finger_map.items():
            if finger in finger_tips:
                distance = HandDetector.calculate_2d_distance(thumb_tip, finger_tips[finger])
                if distance < self.pinch_threshold:
                    if not self._is_gesture_on_cooldown(gesture_type):
                        self._update_gesture_time(gesture_type)
                        return GestureResult(
                            gesture_type=gesture_type,
                            confidence=1.0 - (distance / self.pinch_threshold),
                            hand_info=hand_info,
                            additional_data={
                                'pinched_finger': finger,
                                'distance': distance
                            }
                        )

        return None

    def detect_finger_gestures(self, hand_info: HandInfo) -> Optional[GestureResult]:
        finger_tips = HandDetector.get_finger_tips(hand_info)
        finger_mcps = HandDetector.get_finger_mcps(hand_info)
        landmarks = hand_info.landmarks

        thumb_is_up = finger_tips['thumb'].y < landmarks[3].y
        index_is_extended = finger_tips['index'].y < finger_mcps['index'].y
        middle_is_extended = finger_tips['middle'].y < finger_mcps['middle'].y
        ring_is_extended = finger_tips['ring'].y < finger_mcps['ring'].y
        pinky_is_extended = finger_tips['pinky'].y < finger_mcps['pinky'].y

        all_fingers_extended = index_is_extended and middle_is_extended and ring_is_extended and pinky_is_extended
        all_fingers_folded = not (index_is_extended or middle_is_extended or ring_is_extended or pinky_is_extended)

        if all_fingers_folded:
            gesture_type = 'fist'
            if not self._is_gesture_on_cooldown(gesture_type):
                self._update_gesture_time(gesture_type)
                return GestureResult(
                    gesture_type=gesture_type,
                    confidence=0.9,
                    hand_info=hand_info
                )

        if all_fingers_extended:
            gesture_type = 'open_palm'
            if not self._is_gesture_on_cooldown(gesture_type):
                self._update_gesture_time(gesture_type)
                return GestureResult(
                    gesture_type=gesture_type,
                    confidence=0.9,
                    hand_info=hand_info
                )

        if index_is_extended and not (middle_is_extended or ring_is_extended or pinky_is_extended):
            gesture_type = 'pointing_index'
            return GestureResult(
                gesture_type=gesture_type,
                confidence=0.8,
                hand_info=hand_info,
                additional_data={
                    'finger_position': (finger_tips['index'].x, finger_tips['index'].y)
                }
            )

        if thumb_is_up and not (index_is_extended or middle_is_extended or ring_is_extended or pinky_is_extended):
            if hand_info.handedness == 'Right':
                thumb_is_pointing_up = finger_tips['thumb'].x < landmarks[3].x
            else:
                thumb_is_pointing_up = finger_tips['thumb'].x > landmarks[3].x

            if thumb_is_pointing_up:
                gesture_type = 'thumbs_up'
                if not self._is_gesture_on_cooldown(gesture_type):
                    self._update_gesture_time(gesture_type)
                    return GestureResult(
                        gesture_type=gesture_type,
                        confidence=0.85,
                        hand_info=hand_info
                    )
            else:
                gesture_type = 'thumbs_down'
                if not self._is_gesture_on_cooldown(gesture_type):
                    self._update_gesture_time(gesture_type)
                    return GestureResult(
                        gesture_type=gesture_type,
                        confidence=0.85,
                        hand_info=hand_info
                    )

        return None

    def detect_palm_orientation(self, hand_info: HandInfo) -> Optional[GestureResult]:
        normal = HandDetector.get_palm_normal(hand_info)
        nx, ny, nz = normal

        if ny > 0.7:
            gesture_type = 'palm_flipped'
            if not self._is_gesture_on_cooldown(gesture_type):
                self._update_gesture_time(gesture_type)
                return GestureResult(
                    gesture_type=gesture_type,
                    confidence=abs(ny),
                    hand_info=hand_info,
                    additional_data={
                        'normal_vector': normal
                    }
                )

        return None

    def _update_history(self, hand_info: HandInfo):
        palm_center = HandDetector.get_palm_center(hand_info)
        finger_tips = HandDetector.get_finger_tips(hand_info)

        self._palm_history.append({
            'x': palm_center.x,
            'y': palm_center.y,
            'z': palm_center.z,
            'timestamp': time.time()
        })

        self._finger_history.append({
            'tips': {k: (v.x, v.y, v.z) for k, v in finger_tips.items()},
            'timestamp': time.time()
        })

    def detect_swipe(self, hand_info: HandInfo) -> Optional[GestureResult]:
        if len(self._palm_history) < 10:
            return None

        current = self._palm_history[-1]
        past = self._palm_history[0]

        time_diff = current['timestamp'] - past['timestamp']
        if time_diff < 0.1:
            return None

        dx = current['x'] - past['x']
        dy = current['y'] - past['y']

        speed_x = dx / time_diff
        speed_y = dy / time_diff

        if abs(speed_x) > abs(speed_y):
            if speed_x > self.swipe_threshold:
                gesture_type = 'swipe_right'
            elif speed_x < -self.swipe_threshold:
                gesture_type = 'swipe_left'
            else:
                return None
        else:
            if speed_y > self.swipe_threshold:
                gesture_type = 'swipe_down'
            elif speed_y < -self.swipe_threshold:
                gesture_type = 'swipe_up'
            else:
                return None

        if not self._is_gesture_on_cooldown(gesture_type):
            self._update_gesture_time(gesture_type)
            confidence = min(1.0, max(abs(speed_x), abs(speed_y)) / self.swipe_threshold)
            return GestureResult(
                gesture_type=gesture_type,
                confidence=confidence,
                hand_info=hand_info,
                additional_data={
                    'speed': (speed_x, speed_y),
                    'distance': (dx, dy)
                }
            )

        return None

    def recognize(self, hand_info: HandInfo) -> List[GestureResult]:
        self._update_history(hand_info)
        results: List[GestureResult] = []

        pinch_result = self.detect_pinch(hand_info)
        if pinch_result:
            results.append(pinch_result)

        finger_result = self.detect_finger_gestures(hand_info)
        if finger_result:
            results.append(finger_result)

        orientation_result = self.detect_palm_orientation(hand_info)
        if orientation_result:
            results.append(orientation_result)

        swipe_result = self.detect_swipe(hand_info)
        if swipe_result:
            results.append(swipe_result)

        return results

    def recognize_all(self, hands_info: List[HandInfo]) -> List[GestureResult]:
        all_results = []
        for hand_info in hands_info:
            results = self.recognize(hand_info)
            all_results.extend(results)
        return all_results
