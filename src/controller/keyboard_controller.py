import pyautogui
from typing import List, Union


class KeyboardController:
    def __init__(self):
        pyautogui.PAUSE = 0.05

    def press(self, key: str, presses: int = 1, interval: float = 0.0):
        pyautogui.press(key, presses=presses, interval=interval)

    def typewrite(self, text: str, interval: float = 0.0):
        pyautogui.typewrite(text, interval=interval)

    def hotkey(self, *keys: str, interval: float = 0.0):
        pyautogui.hotkey(*keys, interval=interval)

    def key_down(self, key: str):
        pyautogui.keyDown(key)

    def key_up(self, key: str):
        pyautogui.keyUp(key)

    def copy(self):
        self.hotkey('ctrl', 'c')

    def paste(self):
        self.hotkey('ctrl', 'v')

    def cut(self):
        self.hotkey('ctrl', 'x')

    def undo(self):
        self.hotkey('ctrl', 'z')

    def redo(self):
        self.hotkey('ctrl', 'y')

    def select_all(self):
        self.hotkey('ctrl', 'a')

    def save(self):
        self.hotkey('ctrl', 's')

    def open_file(self):
        self.hotkey('ctrl', 'o')

    def print_document(self):
        self.hotkey('ctrl', 'p')

    def find(self):
        self.hotkey('ctrl', 'f')

    def new_window(self):
        self.hotkey('ctrl', 'n')

    def close_window(self):
        self.hotkey('ctrl', 'w')

    def alt_tab(self, times: int = 1):
        for _ in range(times):
            self.hotkey('alt', 'tab')

    def switch_app_forward(self):
        self.hotkey('alt', 'tab')

    def switch_app_backward(self):
        self.hotkey('alt', 'shift', 'tab')

    def minimize_all(self):
        self.hotkey('win', 'd')

    def show_desktop(self):
        self.minimize_all()

    def open_task_manager(self):
        self.hotkey('ctrl', 'shift', 'esc')

    def open_file_explorer(self):
        self.hotkey('win', 'e')

    def open_run_dialog(self):
        self.hotkey('win', 'r')

    def lock_screen(self):
        self.hotkey('win', 'l')

    def volume_up(self, times: int = 2):
        for _ in range(times):
            self.press('volumeup')

    def volume_down(self, times: int = 2):
        for _ in range(times):
            self.press('volumedown')

    def volume_mute(self):
        self.press('volumemute')

    def play_pause(self):
        self.press('playpause')

    def next_track(self):
        self.press('nexttrack')

    def previous_track(self):
        self.press('prevtrack')

    def delete(self):
        self.press('delete')

    def backspace(self):
        self.press('backspace')

    def enter(self):
        self.press('enter')

    def escape(self):
        self.press('escape')

    def tab(self):
        self.press('tab')

    def arrow_up(self, times: int = 1):
        for _ in range(times):
            self.press('up')

    def arrow_down(self, times: int = 1):
        for _ in range(times):
            self.press('down')

    def arrow_left(self, times: int = 1):
        for _ in range(times):
            self.press('left')

    def arrow_right(self, times: int = 1):
        for _ in range(times):
            self.press('right')
