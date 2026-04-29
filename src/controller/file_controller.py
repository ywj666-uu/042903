import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple
from .keyboard_controller import KeyboardController
from .mouse_controller import MouseController


class FileController:
    def __init__(self):
        self.keyboard = KeyboardController()
        self.mouse = MouseController()

    def open_file_explorer(self, path: Optional[str] = None):
        if path and os.path.exists(path):
            subprocess.Popen(f'explorer "{path}"')
        else:
            self.keyboard.open_file_explorer()

    def open_folder(self, folder_path: str) -> bool:
        if not os.path.exists(folder_path) or not os.path.isdir(folder_path):
            return False

        try:
            self.open_file_explorer(folder_path)
            return True
        except Exception:
            return False

    def select_file_at_position(self, x: int, y: int):
        self.mouse.move_to(x / 1920, y / 1080, smooth=False)
        time.sleep(0.1)
        self.mouse.click()

    def open_file_at_position(self, x: int, y: int):
        self.mouse.move_to(x / 1920, y / 1080, smooth=False)
        time.sleep(0.1)
        self.mouse.double_click()

    def right_click_at_position(self, x: int, y: int):
        self.mouse.move_to(x / 1920, y / 1080, smooth=False)
        time.sleep(0.1)
        self.mouse.right_click()

    def delete_selected(self, permanent: bool = False) -> bool:
        try:
            if permanent:
                self.keyboard.hotkey('shift', 'delete')
                time.sleep(0.3)
                self.keyboard.press('left')
                time.sleep(0.1)
                self.keyboard.enter()
            else:
                self.keyboard.delete()
            return True
        except Exception:
            return False

    def rename_selected(self, new_name: str) -> bool:
        try:
            self.keyboard.press('f2')
            time.sleep(0.3)
            self.keyboard.typewrite(new_name)
            time.sleep(0.1)
            self.keyboard.enter()
            return True
        except Exception:
            return False

    def copy_file(self, source_path: str, dest_path: str) -> bool:
        try:
            if os.path.isdir(source_path):
                shutil.copytree(source_path, os.path.join(dest_path, os.path.basename(source_path)))
            else:
                shutil.copy2(source_path, dest_path)
            return True
        except Exception:
            return False

    def move_file(self, source_path: str, dest_path: str) -> bool:
        try:
            shutil.move(source_path, dest_path)
            return True
        except Exception:
            return False

    def create_new_folder(self, parent_path: str, folder_name: str) -> bool:
        try:
            new_folder_path = os.path.join(parent_path, folder_name)
            if not os.path.exists(new_folder_path):
                os.makedirs(new_folder_path)
                return True
            return False
        except Exception:
            return False

    def create_new_file(self, parent_path: str, file_name: str) -> bool:
        try:
            file_path = os.path.join(parent_path, file_name)
            if not os.path.exists(file_path):
                with open(file_path, 'w', encoding='utf-8') as f:
                    pass
                return True
            return False
        except Exception:
            return False

    def list_files(self, folder_path: str) -> List[str]:
        try:
            if os.path.exists(folder_path) and os.path.isdir(folder_path):
                return os.listdir(folder_path)
            return []
        except Exception:
            return []

    def get_file_info(self, file_path: str) -> Optional[dict]:
        try:
            if not os.path.exists(file_path):
                return None

            stat = os.stat(file_path)
            return {
                'path': file_path,
                'name': os.path.basename(file_path),
                'size': stat.st_size,
                'created': stat.st_ctime,
                'modified': stat.st_mtime,
                'is_directory': os.path.isdir(file_path),
                'is_file': os.path.isfile(file_path)
            }
        except Exception:
            return None

    def get_desktop_path(self) -> str:
        return str(Path.home() / "Desktop")

    def get_documents_path(self) -> str:
        return str(Path.home() / "Documents")

    def get_downloads_path(self) -> str:
        return str(Path.home() / "Downloads")

    def get_pictures_path(self) -> str:
        return str(Path.home() / "Pictures")

    def get_videos_path(self) -> str:
        return str(Path.home() / "Videos")

    def get_music_path(self) -> str:
        return str(Path.home() / "Music")

    def select_all(self):
        self.keyboard.select_all()

    def copy_selection(self):
        self.keyboard.copy()

    def cut_selection(self):
        self.keyboard.cut()

    def paste(self):
        self.keyboard.paste()

    def undo(self):
        self.keyboard.undo()

    def redo(self):
        self.keyboard.redo()

    def drag_and_drop(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        duration: float = 0.3
    ):
        self.mouse.start_drag(start_x, start_y)
        time.sleep(duration)
        self.mouse.move_to(end_x, end_y, smooth=True)
        time.sleep(duration)
        self.mouse.end_drag()

    def virtual_drop_into_folder(
        self,
        source_x: float,
        source_y: float,
        target_folder_path: str,
        screen_x: float,
        screen_y: float
    ) -> bool:
        try:
            self.open_folder(target_folder_path)
            time.sleep(0.5)
            
            self.mouse.start_drag(source_x, source_y)
            time.sleep(0.2)
            self.mouse.move_to(screen_x, screen_y, smooth=True)
            time.sleep(0.2)
            self.mouse.end_drag()
            
            return True
        except Exception:
            return False
