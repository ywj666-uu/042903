import cv2
import time
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config_manager import ConfigManager
from src.capture import CameraCapture, VideoProcessor
from src.hand_tracking import HandDetector
from src.gesture import GestureRecognizer
from src.controller import SystemController
from src.virtual_drag import VirtualDragger


class GestureDesktopAssistant:
    def __init__(self, config_path: str = None):
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.config

        self.camera_config = self.config_manager.get_camera_config()
        self.hand_tracking_config = self.config_manager.get_hand_tracking_config()
        self.gesture_config = self.config_manager.get_gesture_config()
        self.mouse_config = self.config_manager.get_mouse_control_config()
        self.virtual_drag_config = self.config_manager.get_virtual_drag_config()
        self.gesture_mappings = self.config_manager.get_gesture_mappings()

        self.camera = None
        self.video_processor = None
        self.hand_detector = None
        self.gesture_recognizer = None
        self.system_controller = None
        self.virtual_dragger = None

        self._is_running = False
        self._fps = 0
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._executed_actions = []

    def initialize(self) -> bool:
        try:
            self.camera = CameraCapture(
                device_id=self.camera_config.get('device_id', 0),
                width=self.camera_config.get('width', 640),
                height=self.camera_config.get('height', 480),
                fps=self.camera_config.get('fps', 30)
            )

            if not self.camera.initialize():
                print("错误: 无法初始化摄像头")
                return False

            self.video_processor = VideoProcessor()

            self.hand_detector = HandDetector(
                max_num_hands=self.hand_tracking_config.get('max_num_hands', 2),
                min_detection_confidence=self.hand_tracking_config.get('min_detection_confidence', 0.7),
                min_tracking_confidence=self.hand_tracking_config.get('min_tracking_confidence', 0.5)
            )

            self.gesture_recognizer = GestureRecognizer(
                pinch_threshold=self.gesture_config.get('pinch_threshold', 0.05),
                swipe_threshold=self.gesture_config.get('swipe_threshold', 0.3),
                gesture_cooldown=self.gesture_config.get('gesture_cooldown', 1.0),
                hold_duration=self.gesture_config.get('hold_duration', 0.5)
            )

            self.system_controller = SystemController(
                smoothing_factor=self.mouse_config.get('smoothing_factor', 0.5),
                sensitivity=self.mouse_config.get('sensitivity', 1.5),
                cursor_smoothing=self.mouse_config.get('cursor_smoothing', 3)
            )

            self.virtual_dragger = VirtualDragger(
                system_controller=self.system_controller,
                drag_threshold=self.virtual_drag_config.get('drag_threshold', 0.1),
                release_threshold=self.virtual_drag_config.get('release_threshold', 0.15)
            )

            target_folders = self.config_manager.get_target_folders()
            if target_folders:
                self.virtual_dragger.set_target_folders(target_folders)

            return True

        except Exception as e:
            print(f"初始化错误: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _update_fps(self):
        self._frame_count += 1
        current_time = time.time()
        if current_time - self._last_fps_time >= 1.0:
            self._fps = self._frame_count
            self._frame_count = 0
            self._last_fps_time = current_time

    def _process_frame(self, frame):
        self._update_fps()

        hands_info = self.hand_detector.detect(frame)

        gesture_results = []
        if hands_info:
            gesture_results = self.gesture_recognizer.recognize_all(hands_info)

        for result in gesture_results:
            if self.virtual_drag_config.get('enabled', True):
                drop_result = self.virtual_dragger.process_gesture_for_drag(result)
                if drop_result and drop_result.success:
                    print(f"[虚拟拖拽] {drop_result.message}")
                    self._executed_actions.append({
                        'type': 'virtual_drop',
                        'target': drop_result.target_folder.name if drop_result.target_folder else 'Unknown',
                        'timestamp': time.time()
                    })

        if gesture_results:
            executed = self.system_controller.process_gesture_results(
                gesture_results,
                self.gesture_mappings
            )
            if executed:
                for action in executed:
                    print(f"[手势动作] {action['gesture_type']} -> {action['action']}")
                self._executed_actions.extend(executed)

        for result in gesture_results:
            if result.gesture_type == 'pointing_index':
                additional_data = result.additional_data
                if 'finger_position' in additional_data:
                    x, y = additional_data['finger_position']
                    self.system_controller.move_cursor(x, y)

        display_frame = frame.copy()
        display_frame = self.hand_detector.draw_landmarks(display_frame, hands_info)

        screen_width = self.camera_config.get('width', 640)
        screen_height = self.camera_config.get('height', 480)
        display_frame = self.virtual_dragger.draw_target_regions(
            display_frame,
            screen_width,
            screen_height
        )
        display_frame = self.virtual_dragger.draw_drag_indicator(
            display_frame,
            screen_width,
            screen_height
        )

        info = {
            'FPS': self._fps,
            'Hands': len(hands_info),
            'Gestures': len(gesture_results)
        }

        if self.virtual_dragger.is_dragging():
            info['状态'] = '拖拽中'

        active_window = self.system_controller.get_active_window_title()
        if active_window:
            info['窗口'] = active_window[:20] + '...' if len(active_window) > 20 else active_window

        return display_frame, info

    def run(self):
        if not self.initialize():
            print("初始化失败，程序退出")
            return

        self._is_running = True
        print("=" * 50)
        print("隔空取物 - 智能桌面助手")
        print("=" * 50)
        print("操作说明:")
        print("  - 食指指向: 控制鼠标移动")
        print("  - 捏合食指+拇指: 左键点击")
        print("  - 捏合中指+拇指: 右键点击")
        print("  - 握拳: 开始虚拟拖拽")
        print("  - 张开手掌: 释放拖拽/放置")
        print("  - 手掌翻转: 最小化窗口")
        print("  - 滑动手势: 切换窗口/滚动")
        print("  - 大拇指向上/向下: 音量增减")
        print("  - 按 'q' 或 'ESC' 退出")
        print("=" * 50)

        try:
            while self._is_running:
                ret, frame = self.camera.read_frame()
                if not ret or frame is None:
                    continue

                display_frame, info = self._process_frame(frame)

                if not self.video_processor.display_frame(display_frame, info):
                    break

        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"运行时错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()

    def stop(self):
        self._is_running = False

        if self.camera:
            self.camera.release()

        if self.hand_detector:
            self.hand_detector.release()

        if self.system_controller:
            self.system_controller.reset()

        if self.virtual_dragger:
            self.virtual_dragger.reset()

        if self.video_processor:
            self.video_processor.close_windows()

        print("程序已退出")


def main():
    config_path = Path(__file__).parent / "config" / "config.json"
    assistant = GestureDesktopAssistant(str(config_path))
    assistant.run()


if __name__ == "__main__":
    main()
