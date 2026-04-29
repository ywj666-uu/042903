import time
from typing import Optional, Dict, Any, Callable, List
from dataclasses import dataclass, field

from .mouse_controller import MouseController
from .keyboard_controller import KeyboardController
from .window_controller import WindowController
from .file_controller import FileController
from src.gesture import GestureResult


@dataclass
class ActionContext:
    gesture_result: GestureResult
    timestamp: float = field(default_factory=time.time)
    additional_data: Dict[str, Any] = field(default_factory=dict)


class SystemController:
    def __init__(
        self,
        smoothing_factor: float = 0.5,
        sensitivity: float = 1.5,
        cursor_smoothing: int = 3
    ):
        self.mouse = MouseController(
            smoothing_factor=smoothing_factor,
            sensitivity=sensitivity,
            cursor_smoothing=cursor_smoothing
        )
        self.keyboard = KeyboardController()
        self.window = WindowController()
        self.file = FileController()

        self._action_handlers: Dict[str, Callable] = {}
        self._default_handlers: Dict[str, Callable] = self._get_default_handlers()
        self._last_cursor_position: Optional[tuple] = None

    def _get_default_handlers(self) -> Dict[str, Callable]:
        return {
            'left_click': self._handle_left_click,
            'right_click': self._handle_right_click,
            'double_click': self._handle_double_click,
            'drag_start': self._handle_drag_start,
            'drag_release': self._handle_drag_release,
            'cursor_control': self._handle_cursor_control,
            'minimize_window': self._handle_minimize_window,
            'maximize_window': self._handle_maximize_window,
            'switch_window_prev': self._handle_switch_window_prev,
            'switch_window_next': self._handle_switch_window_next,
            'scroll_up': self._handle_scroll_up,
            'scroll_down': self._handle_scroll_down,
            'scroll_left': self._handle_scroll_left,
            'scroll_right': self._handle_scroll_right,
            'volume_up': self._handle_volume_up,
            'volume_down': self._handle_volume_down,
            'volume_mute': self._handle_volume_mute,
            'show_desktop': self._handle_show_desktop,
            'close_window': self._handle_close_window,
            'delete_selected': self._handle_delete_selected,
            'copy_selection': self._handle_copy_selection,
            'paste': self._handle_paste,
            'undo': self._handle_undo,
            'redo': self._handle_redo,
            'select_all': self._handle_select_all,
            'open_file_explorer': self._handle_open_file_explorer,
            'play_pause': self._handle_play_pause,
            'next_track': self._handle_next_track,
            'previous_track': self._handle_previous_track,
        }

    def _handle_left_click(self, context: ActionContext):
        self.mouse.click(button='left')

    def _handle_right_click(self, context: ActionContext):
        self.mouse.right_click()

    def _handle_double_click(self, context: ActionContext):
        self.mouse.double_click()

    def _handle_drag_start(self, context: ActionContext):
        additional_data = context.gesture_result.additional_data
        if 'finger_position' in additional_data:
            x, y = additional_data['finger_position']
            self.mouse.start_drag(x, y)
        else:
            self.mouse.start_drag()

    def _handle_drag_release(self, context: ActionContext):
        additional_data = context.gesture_result.additional_data
        if 'finger_position' in additional_data:
            x, y = additional_data['finger_position']
            self.mouse.end_drag(x, y)
        else:
            self.mouse.end_drag()

    def _handle_cursor_control(self, context: ActionContext):
        additional_data = context.gesture_result.additional_data
        if 'finger_position' in additional_data:
            x, y = additional_data['finger_position']
            self._last_cursor_position = self.mouse.move_to(x, y)

    def _handle_minimize_window(self, context: ActionContext):
        self.window.minimize_active_window()

    def _handle_maximize_window(self, context: ActionContext):
        self.window.maximize_active_window()

    def _handle_switch_window_prev(self, context: ActionContext):
        self.window.switch_window_backward()

    def _handle_switch_window_next(self, context: ActionContext):
        self.window.switch_window_forward()

    def _handle_scroll_up(self, context: ActionContext):
        self.mouse.scroll_up(clicks=5)

    def _handle_scroll_down(self, context: ActionContext):
        self.mouse.scroll_down(clicks=5)

    def _handle_scroll_left(self, context: ActionContext):
        self.mouse.scroll_left(clicks=5)

    def _handle_scroll_right(self, context: ActionContext):
        self.mouse.scroll_right(clicks=5)

    def _handle_volume_up(self, context: ActionContext):
        self.keyboard.volume_up(times=3)

    def _handle_volume_down(self, context: ActionContext):
        self.keyboard.volume_down(times=3)

    def _handle_volume_mute(self, context: ActionContext):
        self.keyboard.volume_mute()

    def _handle_show_desktop(self, context: ActionContext):
        self.window.show_desktop()

    def _handle_close_window(self, context: ActionContext):
        self.window.close_active_window()

    def _handle_delete_selected(self, context: ActionContext):
        self.file.delete_selected()

    def _handle_copy_selection(self, context: ActionContext):
        self.file.copy_selection()

    def _handle_paste(self, context: ActionContext):
        self.file.paste()

    def _handle_undo(self, context: ActionContext):
        self.file.undo()

    def _handle_redo(self, context: ActionContext):
        self.file.redo()

    def _handle_select_all(self, context: ActionContext):
        self.file.select_all()

    def _handle_open_file_explorer(self, context: ActionContext):
        self.file.open_file_explorer()

    def _handle_play_pause(self, context: ActionContext):
        self.keyboard.play_pause()

    def _handle_next_track(self, context: ActionContext):
        self.keyboard.next_track()

    def _handle_previous_track(self, context: ActionContext):
        self.keyboard.previous_track()

    def register_action_handler(self, gesture_type: str, handler: Callable[[ActionContext], None]):
        self._action_handlers[gesture_type] = handler

    def unregister_action_handler(self, gesture_type: str):
        if gesture_type in self._action_handlers:
            del self._action_handlers[gesture_type]

    def execute_gesture_action(self, gesture_type: str, context: ActionContext) -> bool:
        if gesture_type in self._action_handlers:
            self._action_handlers[gesture_type](context)
            return True
        elif gesture_type in self._default_handlers:
            self._default_handlers[gesture_type](context)
            return True
        return False

    def process_gesture_results(self, results: List[GestureResult], gesture_mappings: Dict[str, Dict]) -> List[dict]:
        executed_actions = []

        for result in results:
            gesture_type = result.gesture_type

            if gesture_type in gesture_mappings:
                mapping = gesture_mappings[gesture_type]
                action = mapping.get('action', gesture_type)

                context = ActionContext(
                    gesture_result=result,
                    additional_data={
                        'mapping': mapping
                    }
                )

                if self.execute_gesture_action(action, context):
                    executed_actions.append({
                        'gesture_type': gesture_type,
                        'action': action,
                        'confidence': result.confidence,
                        'timestamp': result.timestamp
                    })

        return executed_actions

    def move_cursor(self, x: float, y: float) -> tuple:
        self._last_cursor_position = self.mouse.move_to(x, y)
        return self._last_cursor_position

    def get_cursor_position(self) -> tuple:
        return self.mouse.get_position()

    def is_dragging(self) -> bool:
        return self.mouse.is_dragging()

    def reset(self):
        self.mouse.reset()
        self._last_cursor_position = None

    def get_active_window_title(self) -> str:
        return self.window.get_active_window_title()
