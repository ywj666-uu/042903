import pyautogui
import time
from typing import Optional, List, Tuple
from .keyboard_controller import KeyboardController


class WindowController:
    def __init__(self):
        self.keyboard = KeyboardController()

    def get_active_window_title(self) -> str:
        try:
            active_window = pyautogui.getActiveWindow()
            if active_window:
                return active_window.title
            return ""
        except Exception:
            return ""

    def get_all_windows(self) -> List:
        try:
            return pyautogui.getAllWindows()
        except Exception:
            return []

    def get_windows_with_title(self, title: str) -> List:
        try:
            return pyautogui.getWindowsWithTitle(title)
        except Exception:
            return []

    def minimize_active_window(self):
        self.keyboard.hotkey('win', 'down')
        time.sleep(0.1)
        self.keyboard.hotkey('win', 'down')

    def maximize_active_window(self):
        self.keyboard.hotkey('win', 'up')

    def restore_window(self):
        self.keyboard.hotkey('win', 'down')

    def close_active_window(self):
        self.keyboard.hotkey('alt', 'f4')

    def switch_window_forward(self):
        self.keyboard.switch_app_forward()

    def switch_window_backward(self):
        self.keyboard.switch_app_backward()

    def show_desktop(self):
        self.keyboard.show_desktop()

    def snap_window_left(self):
        self.keyboard.hotkey('win', 'left')

    def snap_window_right(self):
        self.keyboard.hotkey('win', 'right')

    def snap_window_top_left(self):
        self.keyboard.hotkey('win', 'left')
        time.sleep(0.1)
        self.keyboard.hotkey('win', 'up')

    def snap_window_top_right(self):
        self.keyboard.hotkey('win', 'right')
        time.sleep(0.1)
        self.keyboard.hotkey('win', 'up')

    def snap_window_bottom_left(self):
        self.keyboard.hotkey('win', 'left')
        time.sleep(0.1)
        self.keyboard.hotkey('win', 'down')

    def snap_window_bottom_right(self):
        self.keyboard.hotkey('win', 'right')
        time.sleep(0.1)
        self.keyboard.hotkey('win', 'down')

    def cycle_desktops_forward(self):
        self.keyboard.hotkey('win', 'ctrl', 'right')

    def cycle_desktops_backward(self):
        self.keyboard.hotkey('win', 'ctrl', 'left')

    def open_task_view(self):
        self.keyboard.hotkey('win', 'tab')

    def focus_window(self, window_title: str, partial_match: bool = True) -> bool:
        try:
            if partial_match:
                windows = self.get_windows_with_title(window_title)
            else:
                windows = [w for w in self.get_all_windows() if w.title == window_title]

            if windows:
                window = windows[0]
                if window.isMinimized:
                    window.restore()
                window.activate()
                return True
        except Exception:
            pass
        return False

    def move_window_to_position(self, x: int, y: int):
        self.keyboard.hotkey('alt', 'space')
        time.sleep(0.1)
        self.keyboard.press('m')
        time.sleep(0.1)
        pyautogui.moveTo(x, y)
        self.keyboard.press('enter')
