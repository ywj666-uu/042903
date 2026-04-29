import json
import os
from typing import Dict, Any, Optional
from pathlib import Path


class ConfigManager:
    DEFAULT_CONFIG = {
        "camera": {
            "device_id": 0,
            "width": 640,
            "height": 480,
            "fps": 30
        },
        "hand_tracking": {
            "max_num_hands": 2,
            "min_detection_confidence": 0.7,
            "min_tracking_confidence": 0.5
        },
        "gesture": {
            "pinch_threshold": 0.05,
            "swipe_threshold": 0.3,
            "gesture_cooldown": 1.0,
            "hold_duration": 0.5
        },
        "mouse_control": {
            "smoothing_factor": 0.5,
            "sensitivity": 1.5,
            "cursor_smoothing": 3
        },
        "virtual_drag": {
            "enabled": True,
            "drag_threshold": 0.1,
            "release_threshold": 0.15,
            "target_folders": [
                {
                    "name": "Documents",
                    "path": "C:\\Users\\%USERNAME%\\Documents",
                    "screen_region": {"x": 0.7, "y": 0.1, "width": 0.2, "height": 0.2}
                },
                {
                    "name": "Pictures",
                    "path": "C:\\Users\\%USERNAME%\\Pictures",
                    "screen_region": {"x": 0.7, "y": 0.4, "width": 0.2, "height": 0.2}
                },
                {
                    "name": "Downloads",
                    "path": "C:\\Users\\%USERNAME%\\Downloads",
                    "screen_region": {"x": 0.7, "y": 0.7, "width": 0.2, "height": 0.2}
                }
            ]
        },
        "gesture_mappings": {
            "pinch_index_thumb": {
                "action": "left_click",
                "description": "捏合食指和拇指 - 左键点击"
            },
            "pinch_middle_thumb": {
                "action": "right_click",
                "description": "捏合中指和拇指 - 右键点击"
            },
            "fist": {
                "action": "drag_start",
                "description": "握拳 - 开始拖拽"
            },
            "open_palm": {
                "action": "drag_release",
                "description": "张开手掌 - 释放拖拽"
            },
            "palm_flipped": {
                "action": "minimize_window",
                "description": "手掌翻转 - 最小化窗口"
            },
            "swipe_left": {
                "action": "switch_window_prev",
                "description": "向左滑动 - 切换到上一个窗口"
            },
            "swipe_right": {
                "action": "switch_window_next",
                "description": "向右滑动 - 切换到下一个窗口"
            },
            "swipe_up": {
                "action": "scroll_up",
                "description": "向上滑动 - 向上滚动"
            },
            "swipe_down": {
                "action": "scroll_down",
                "description": "向下滑动 - 向下滚动"
            },
            "thumbs_up": {
                "action": "volume_up",
                "description": "竖起大拇指 - 音量增加"
            },
            "thumbs_down": {
                "action": "volume_down",
                "description": "拇指向下 - 音量减少"
            },
            "pointing_index": {
                "action": "cursor_control",
                "description": "食指指向 - 控制鼠标移动"
            }
        }
    }

    def __init__(self, config_path: Optional[str] = None):
        self._config_path = config_path or self._get_default_config_path()
        self._config: Dict[str, Any] = {}
        self.load()

    @staticmethod
    def _get_default_config_path() -> str:
        project_root = Path(__file__).parent.parent
        config_path = project_root / "config" / "config.json"
        return str(config_path)

    def load(self) -> bool:
        try:
            if os.path.exists(self._config_path):
                with open(self._config_path, 'r', encoding='utf-8') as f:
                    self._config = json.load(f)
                self._merge_with_defaults()
                return True
            else:
                self._config = self.DEFAULT_CONFIG.copy()
                return False
        except Exception:
            self._config = self.DEFAULT_CONFIG.copy()
            return False

    def _merge_with_defaults(self):
        def deep_merge(default: Dict, current: Dict) -> Dict:
            result = default.copy()
            for key, value in current.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result

        self._config = deep_merge(self.DEFAULT_CONFIG, self._config)

    def save(self) -> bool:
        try:
            config_dir = os.path.dirname(self._config_path)
            if config_dir and not os.path.exists(config_dir):
                os.makedirs(config_dir)

            with open(self._config_path, 'w', encoding='utf-8') as f:
                json.dump(self._config, f, indent=4, ensure_ascii=False)
            return True
        except Exception:
            return False

    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value

    def set(self, key: str, value: Any):
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value

    def get_camera_config(self) -> Dict[str, Any]:
        return self.get('camera', {})

    def get_hand_tracking_config(self) -> Dict[str, Any]:
        return self.get('hand_tracking', {})

    def get_gesture_config(self) -> Dict[str, Any]:
        return self.get('gesture', {})

    def get_mouse_control_config(self) -> Dict[str, Any]:
        return self.get('mouse_control', {})

    def get_virtual_drag_config(self) -> Dict[str, Any]:
        return self.get('virtual_drag', {})

    def get_gesture_mappings(self) -> Dict[str, Dict]:
        return self.get('gesture_mappings', {})

    def get_target_folders(self) -> list:
        return self.get('virtual_drag.target_folders', [])

    def reset_to_defaults(self):
        self._config = self.DEFAULT_CONFIG.copy()

    @property
    def config(self) -> Dict[str, Any]:
        return self._config.copy()

    @property
    def config_path(self) -> str:
        return self._config_path
