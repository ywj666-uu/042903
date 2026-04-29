import pyautogui
import time
from typing import Tuple, Optional
from collections import deque


class MouseController:
    def __init__(
        self,
        smoothing_factor: float = 0.5,
        sensitivity: float = 1.5,
        cursor_smoothing: int = 3
    ):
        self.smoothing_factor = smoothing_factor
        self.sensitivity = sensitivity
        self.cursor_smoothing = cursor_smoothing

        self._last_position: Optional[Tuple[float, float]] = None
        self._position_history: deque = deque(maxlen=cursor_smoothing)
        self._is_dragging = False
        self._drag_start_position: Optional[Tuple[int, int]] = None

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05

    def _get_screen_size(self) -> Tuple[int, int]:
        return pyautogui.size()

    def _normalize_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        screen_width, screen_height = self._get_screen_size()
        
        clamped_x = max(0.0, min(1.0, x))
        clamped_y = max(0.0, min(1.0, y))

        screen_x = int(clamped_x * screen_width)
        screen_y = int(clamped_y * screen_height)

        return screen_x, screen_y

    def _smooth_position(self, x: int, y: int) -> Tuple[int, int]:
        self._position_history.append((x, y))

        if len(self._position_history) < self.cursor_smoothing:
            return x, y

        avg_x = int(sum(p[0] for p in self._position_history) / len(self._position_history))
        avg_y = int(sum(p[1] for p in self._position_history) / len(self._position_history))

        return avg_x, avg_y

    def move_to(self, x: float, y: float, smooth: bool = True) -> Tuple[int, int]:
        screen_x, screen_y = self._normalize_to_screen(x, y)

        if smooth:
            screen_x, screen_y = self._smooth_position(screen_x, screen_y)

        if self._is_dragging:
            pyautogui.dragTo(screen_x, screen_y, duration=0)
        else:
            pyautogui.moveTo(screen_x, screen_y, duration=0)

        self._last_position = (screen_x, screen_y)
        return screen_x, screen_y

    def click(self, button: str = 'left', clicks: int = 1, interval: float = 0.0):
        pyautogui.click(button=button, clicks=clicks, interval=interval)

    def double_click(self, button: str = 'left'):
        pyautogui.doubleClick(button=button)

    def right_click(self):
        pyautogui.rightClick()

    def middle_click(self):
        pyautogui.middleClick()

    def start_drag(self, x: Optional[float] = None, y: Optional[float] = None, button: str = 'left'):
        if x is not None and y is not None:
            screen_x, screen_y = self._normalize_to_screen(x, y)
            pyautogui.moveTo(screen_x, screen_y)
        else:
            screen_x, screen_y = pyautogui.position()

        pyautogui.mouseDown(button=button)
        self._is_dragging = True
        self._drag_start_position = (screen_x, screen_y)

    def end_drag(self, x: Optional[float] = None, y: Optional[float] = None, button: str = 'left'):
        if x is not None and y is not None:
            screen_x, screen_y = self._normalize_to_screen(x, y)
            pyautogui.moveTo(screen_x, screen_y)

        pyautogui.mouseUp(button=button)
        self._is_dragging = False
        self._drag_start_position = None

    def scroll(self, clicks: int, direction: str = 'vertical'):
        if direction == 'vertical':
            pyautogui.scroll(clicks)
        elif direction == 'horizontal':
            pyautogui.hscroll(clicks)

    def scroll_up(self, clicks: int = 3):
        self.scroll(clicks, direction='vertical')

    def scroll_down(self, clicks: int = 3):
        self.scroll(-clicks, direction='vertical')

    def scroll_left(self, clicks: int = 3):
        self.scroll(-clicks, direction='horizontal')

    def scroll_right(self, clicks: int = 3):
        self.scroll(clicks, direction='horizontal')

    def get_position(self) -> Tuple[int, int]:
        return pyautogui.position()

    def is_dragging(self) -> bool:
        return self._is_dragging

    def reset(self):
        if self._is_dragging:
            self.end_drag()
        self._last_position = None
        self._position_history.clear()
