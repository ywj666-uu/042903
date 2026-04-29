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
from src.virtual_drag import PhysicsDragger
from src.physics import Vector2D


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
        self.physics_dragger = None

        self._is_running = False
        self._fps = 0
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._executed_actions = []
        self._last_frame_time = None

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

            gravity_strength = self.virtual_drag_config.get('gravity_strength', 12.0)
            self.physics_dragger = PhysicsDragger(
                system_controller=self.system_controller,
                gravity=Vector2D(0, gravity_strength),
                body_mass=self.virtual_drag_config.get('body_mass', 1.0),
                body_radius=self.virtual_drag_config.get('body_radius', 0.015),
                restitution=self.virtual_drag_config.get('restitution', 0.6),
                friction=self.virtual_drag_config.get('friction', 0.3),
                drag_coefficient=self.virtual_drag_config.get('drag_coefficient', 0.47)
            )

            target_folders = self.config_manager.get_target_folders()
            if target_folders:
                self.physics_dragger.set_target_folders(target_folders)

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

    def _get_dt(self) -> float:
        current_time = time.time()
        if self._last_frame_time is None:
            self._last_frame_time = current_time
            return 0.016
        
        dt = current_time - self._last_frame_time
        self._last_frame_time = current_time
        
        return min(dt, 0.1)

    def _process_frame(self, frame):
        self._update_fps()
        dt = self._get_dt()

        hands_info = self.hand_detector.detect(frame)

        gesture_results = []
        if hands_info:
            gesture_results = self.gesture_recognizer.recognize_all(hands_info)

        for result in gesture_results:
            if self.virtual_drag_config.get('enabled', True):
                drop_result = self.physics_dragger.process_gesture_for_drag(result)
                if drop_result and drop_result.success:
                    print(f"[物理拖拽] {drop_result.message}")
                    print(f"   - 抛掷力度: {drop_result.throw_power:.2f}")
                    print(f"   - 初速度: ({drop_result.velocity.x:.3f}, {drop_result.velocity.y:.3f})")
                    self._executed_actions.append({
                        'type': 'physics_drop',
                        'target': drop_result.target_folder.name if drop_result.target_folder else 'Unknown',
                        'throw_power': drop_result.throw_power,
                        'timestamp': time.time()
                    })
                elif drop_result and not drop_result.success and drop_result.velocity.magnitude() > 0.01:
                    print(f"[物理抛掷] 未命中目标，抛掷力度: {drop_result.throw_power:.2f}")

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

        self.physics_dragger.update_physics(dt)

        display_frame = frame.copy()
        display_frame = self.hand_detector.draw_landmarks(display_frame, hands_info)

        screen_width = self.camera_config.get('width', 640)
        screen_height = self.camera_config.get('height', 480)
        
        display_frame = self.physics_dragger.draw_visuals(
            display_frame,
            screen_width,
            screen_height
        )

        info = {
            'FPS': self._fps,
            'Hands': len(hands_info),
            'Gestures': len(gesture_results)
        }

        if self.physics_dragger.is_dragging():
            info['状态'] = '抓取中'
            
            drag_state = self.physics_dragger.get_drag_state()
            if drag_state.throw_power:
                speed = drag_state.throw_power.get('speed', 0)
                if speed > 0.01:
                    info['速度'] = f"{speed:.2f}"

        if self.physics_dragger.is_being_thrown():
            info['状态'] = '飞行中'

        active_window = self.system_controller.get_active_window_title()
        if active_window:
            info['窗口'] = active_window[:20] + '...' if len(active_window) > 20 else active_window

        return display_frame, info

    def run(self):
        if not self.initialize():
            print("初始化失败，程序退出")
            return

        self._is_running = True
        print("=" * 60)
        print("隔空取物 - 智能桌面助手 (物理引擎版)")
        print("=" * 60)
        print("【物理引擎特性】")
        print("  - 虚拟刚体模拟 (质量、重力、摩擦、空气阻力)")
        print("  - 真实的抛物线轨迹预测")
        print("  - 基于手部加速度的抛掷力度计算")
        print("  - 粒子拖尾效果和碰撞火花")
        print("  - 目标区域动态高亮")
        print()
        print("【操作说明】")
        print("  - 食指指向: 控制鼠标移动")
        print("  - 捏合食指+拇指: 左键点击 / 开始抓取")
        print("  - 捏合中指+拇指: 右键点击")
        print("  - 握拳: 开始抓取虚拟物体")
        print("  - 张开手掌: 释放并抛掷 (根据速度计算力度)")
        print("  - 手掌翻转: 最小化窗口")
        print("  - 滑动手势: 切换窗口/滚动")
        print("  - 大拇指向上/向下: 音量增减")
        print("  - 按 'q' 或 'ESC' 退出")
        print("=" * 60)
        print()
        print("【提示】")
        print("  - 抓取后快速挥动，物体将以更高速度抛出！")
        print("  - 观察轨迹预测线，对准目标文件夹抛掷！")
        print("=" * 60)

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

        if self.physics_dragger:
            self.physics_dragger.reset()

        if self.video_processor:
            self.video_processor.close_windows()

        print("程序已退出")


def main():
    config_path = Path(__file__).parent / "config" / "config.json"
    assistant = GestureDesktopAssistant(str(config_path))
    assistant.run()


if __name__ == "__main__":
    main()
