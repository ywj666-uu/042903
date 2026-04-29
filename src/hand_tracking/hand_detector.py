import cv2
import mediapipe as mp
import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass


@dataclass
class HandLandmark:
    x: float
    y: float
    z: float


@dataclass
class HandInfo:
    landmarks: List[HandLandmark]
    handedness: str
    confidence: float
    world_landmarks: Optional[List[HandLandmark]] = None


class HandDetector:
    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5
    ):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils

        self.connections = self.mp_hands.HAND_CONNECTIONS
        self._last_detection: Optional[List[HandInfo]] = None

    def detect(self, frame: np.ndarray) -> List[HandInfo]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.hands.process(rgb_frame)
        rgb_frame.flags.writeable = True

        hands_info = []

        if results.multi_hand_landmarks:
            for idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append(HandLandmark(x=lm.x, y=lm.y, z=lm.z))

                world_landmarks = None
                if results.multi_hand_world_landmarks:
                    world_landmarks = []
                    for lm in results.multi_hand_world_landmarks[idx].landmark:
                        world_landmarks.append(HandLandmark(x=lm.x, y=lm.y, z=lm.z))

                hands_info.append(
                    HandInfo(
                        landmarks=landmarks,
                        handedness=handedness.classification[0].label,
                        confidence=handedness.classification[0].score,
                        world_landmarks=world_landmarks
                    )
                )

        self._last_detection = hands_info
        return hands_info

    def draw_landmarks(self, frame: np.ndarray, hands_info: Optional[List[HandInfo]] = None) -> np.ndarray:
        if hands_info is None:
            hands_info = self._last_detection

        if not hands_info:
            return frame

        h, w, _ = frame.shape

        for hand_info in hands_info:
            for lm in hand_info.landmarks:
                x, y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            for connection in self.connections:
                start_idx, end_idx = connection
                if start_idx < len(hand_info.landmarks) and end_idx < len(hand_info.landmarks):
                    start = hand_info.landmarks[start_idx]
                    end = hand_info.landmarks[end_idx]
                    start_pt = (int(start.x * w), int(start.y * h))
                    end_pt = (int(end.x * w), int(end.y * h))
                    cv2.line(frame, start_pt, end_pt, (0, 255, 0), 2)

            wrist = hand_info.landmarks[0]
            wrist_pt = (int(wrist.x * w), int(wrist.y * h - 20))
            text = f"{hand_info.handedness} ({hand_info.confidence:.2f})"
            cv2.putText(frame, text, wrist_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        return frame

    def get_finger_tips(self, hand_info: HandInfo) -> Dict[str, HandLandmark]:
        finger_tip_indices = {
            'thumb': 4,
            'index': 8,
            'middle': 12,
            'ring': 16,
            'pinky': 20
        }

        return {
            finger: hand_info.landmarks[idx]
            for finger, idx in finger_tip_indices.items()
        }

    def get_finger_mcps(self, hand_info: HandInfo) -> Dict[str, HandLandmark]:
        finger_mcp_indices = {
            'thumb': 2,
            'index': 5,
            'middle': 9,
            'ring': 13,
            'pinky': 17
        }

        return {
            finger: hand_info.landmarks[idx]
            for finger, idx in finger_mcp_indices.items()
        }

    def get_palm_center(self, hand_info: HandInfo) -> HandLandmark:
        wrist = hand_info.landmarks[0]
        middle_mcp = hand_info.landmarks[9]
        
        return HandLandmark(
            x=(wrist.x + middle_mcp.x) / 2,
            y=(wrist.y + middle_mcp.y) / 2,
            z=(wrist.z + middle_mcp.z) / 2
        )

    @staticmethod
    def calculate_distance(point1: HandLandmark, point2: HandLandmark) -> float:
        return np.sqrt(
            (point1.x - point2.x) ** 2 +
            (point1.y - point2.y) ** 2 +
            (point1.z - point2.z) ** 2
        )

    @staticmethod
    def calculate_2d_distance(point1: HandLandmark, point2: HandLandmark) -> float:
        return np.sqrt(
            (point1.x - point2.x) ** 2 +
            (point1.y - point2.y) ** 2
        )

    def get_palm_normal(self, hand_info: HandInfo) -> Tuple[float, float, float]:
        wrist = hand_info.landmarks[0]
        index_mcp = hand_info.landmarks[5]
        pinky_mcp = hand_info.landmarks[17]

        v1 = np.array([index_mcp.x - wrist.x, index_mcp.y - wrist.y, index_mcp.z - wrist.z])
        v2 = np.array([pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y, pinky_mcp.z - wrist.z])

        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        
        if norm > 0:
            normal = normal / norm

        return (normal[0], normal[1], normal[2])

    def release(self):
        if hasattr(self, 'hands') and self.hands:
            self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
