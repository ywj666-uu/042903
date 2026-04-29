import cv2
import numpy as np
from typing import Optional, Callable, Tuple


class VideoProcessor:
    def __init__(self):
        self._display_window_name = "隔空取物 - 智能桌面助手"
        self._is_display_enabled = True
        self._frame_callbacks: list = []

    def add_frame_callback(self, callback: Callable[[np.ndarray], Optional[np.ndarray]]):
        self._frame_callbacks.append(callback)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        processed_frame = frame.copy()
        
        for callback in self._frame_callbacks:
            result = callback(processed_frame)
            if result is not None:
                processed_frame = result

        return processed_frame

    def display_frame(self, frame: np.ndarray, additional_info: Optional[dict] = None) -> bool:
        if not self._is_display_enabled:
            return True

        display_frame = frame.copy()

        if additional_info:
            y_offset = 30
            for key, value in additional_info.items():
                text = f"{key}: {value}"
                cv2.putText(
                    display_frame,
                    text,
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                y_offset += 30

        cv2.imshow(self._display_window_name, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            return False
        
        return True

    def set_display_enabled(self, enabled: bool):
        self._is_display_enabled = enabled

    def close_windows(self):
        cv2.destroyAllWindows()

    @staticmethod
    def draw_landmarks(frame: np.ndarray, landmarks: list, connections: Optional[list] = None) -> np.ndarray:
        h, w, _ = frame.shape
        
        for landmark in landmarks:
            x, y = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        if connections:
            for connection in connections:
                start_idx, end_idx = connection
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    start = landmarks[start_idx]
                    end = landmarks[end_idx]
                    start_pt = (int(start.x * w), int(start.y * h))
                    end_pt = (int(end.x * w), int(end.y * h))
                    cv2.line(frame, start_pt, end_pt, (0, 255, 0), 2)

        return frame

    @staticmethod
    def draw_text(frame: np.ndarray, text: str, position: Tuple[int, int], 
                  color: Tuple[int, int, int] = (0, 255, 0), 
                  font_scale: float = 1.0, thickness: int = 2) -> np.ndarray:
        cv2.putText(
            frame,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness
        )
        return frame
