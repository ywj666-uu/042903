import cv2
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.industrial import (
    SLAMMaintenanceSystem,
    MaintenanceMode,
    VibrationDiagnosisSystem
)


class IndustrialMaintenanceDemo:
    MODE_NAMES = {
        MaintenanceMode.VISUALIZATION: "可视化模式 - 3D模型叠加与虚实遮挡",
        MaintenanceMode.DIAGNOSIS: "故障诊断模式 - 光流分析与热成像检测",
        MaintenanceMode.MAINTENANCE_GUIDE: "维修指引模式 - 知识图谱动态路径生成",
        MaintenanceMode.SLAM_MAPPING: "SLAM建图模式 - 无标记环境理解"
    }

    def __init__(
        self,
        camera_id: int = 0,
        camera_width: int = 640,
        camera_height: int = 480
    ):
        self.camera_id = camera_id
        self.camera_width = camera_width
        self.camera_height = camera_height
        
        self.cap = None
        
        self.slam_system: SLAMMaintenanceSystem = None
        self.vibration_diagnosis: VibrationDiagnosisSystem = None
        
        self._is_running = False
        
    def initialize(self) -> bool:
        print("=" * 70)
        print("工业维护智能系统 - SLAM与知识图谱驱动版")
        print("=" * 70)
        print()
        print("【核心技术模块】")
        print("  1. 轻量级SLAM系统 (替代ARuco标记)")
        print("     - ORB特征提取与匹配")
        print("     - 视觉里程计与位姿估计")
        print("     - 三角测量与3D地图构建")
        print("     - 高精度虚实遮挡渲染")
        print()
        print("  2. 知识图谱与BOM数据库")
        print("     - 设备-部件-故障关系建模")
        print("     - 动态维修路径推理")
        print("     - 个性化维修指南生成")
        print()
        print("  3. 内部故障可视化")
        print("     - 光流法异常运动检测")
        print("     - 热成像温度梯度分析")
        print("     - 震动频谱故障诊断")
        print("     - 故障热力图AR叠加")
        print()
        
        try:
            print("[初始化] 正在打开摄像头...")
            self.cap = cv2.VideoCapture(self.camera_id)
            
            if not self.cap.isOpened():
                print(f"错误: 无法打开摄像头 {self.camera_id}")
                return False
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
            
            actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print(f"[初始化] 摄像头分辨率: {int(actual_width)} x {int(actual_height)}")
            
            print("[初始化] 正在创建SLAM维护系统...")
            self.slam_system = SLAMMaintenanceSystem(
                camera_width=int(actual_width),
                camera_height=int(actual_height)
            )
            
            print("[初始化] 正在加载知识图谱和BOM数据库...")
            self.slam_system.initialize_sample_equipment()
            
            print("[初始化] 正在初始化震动诊断系统...")
            try:
                self.vibration_diagnosis = VibrationDiagnosisSystem()
                print("[初始化] 震动诊断系统就绪")
            except Exception as e:
                print(f"[初始化] 震动诊断系统警告: {e} (将使用模拟数据)")
                self.vibration_diagnosis = None
            
            print()
            print("=" * 70)
            print("初始化完成！")
            print()
            print("【操作说明】")
            print("  - 'm' 键: 切换工作模式")
            print("  - 'n' 键: 维修指引下一步")
            print("  - 's' 键: 保存当前状态")
            print("  - 'r' 键: 重置系统")
            print("  - 'q' 键或 'ESC' 键: 退出程序")
            print()
            print("【模式说明】")
            for mode, desc in self.MODE_NAMES.items():
                print(f"  - {desc}")
            print("=" * 70)
            print()
            print("提示: 移动摄像头以帮助SLAM系统初始化追踪")
            print("      在故障诊断模式下，画面中的异常运动会被高亮显示")
            
            return True
            
        except Exception as e:
            print(f"初始化错误: {e}")
            import traceback
            traceback.print_exc()
            return False
            
    def _get_vibration_data(self) -> dict:
        if self.vibration_diagnosis and self.vibration_diagnosis.is_initialized():
            try:
                data = self.vibration_diagnosis.capture_and_analyze()
                return {
                    'rms_value': data.rms_value,
                    'peak_value': data.peak_value,
                    'kurtosis': data.kurtosis,
                    'crest_factor': data.crest_factor
                }
            except Exception:
                pass
        
        import numpy as np
        from random import random
        
        base_rms = 0.05 + random() * 0.03
        kurtosis = 3.0 + random() * 2.0
        
        if random() < 0.02:
            kurtosis = 6.0 + random() * 4.0
            
        return {
            'rms_value': base_rms,
            'peak_value': base_rms * 3.0,
            'kurtosis': kurtosis,
            'crest_factor': 3.0 + random() * 2.0
        }
        
    def run(self):
        if not self.initialize():
            print("初始化失败，程序退出")
            return
            
        self._is_running = True
        
        try:
            while self._is_running:
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    continue
                    
                frame = cv2.flip(frame, 1)
                
                vibration_data = self._get_vibration_data()
                
                display_frame, diagnostics = self.slam_system.process_frame(
                    frame,
                    vibration_data=vibration_data
                )
                
                cv2.imshow("工业维护智能系统", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    print("\n[用户] 退出程序")
                    break
                    
                elif key == ord('m'):
                    self.slam_system.next_mode()
                    
                elif key == ord('n'):
                    success = self.slam_system.next_maintenance_step()
                    if not success and self.slam_system.current_maintenance_path:
                        print("[维修指引] 维修步骤已完成！")
                        
                elif key == ord('s'):
                    stats = self.slam_system.get_system_stats()
                    print(f"[状态保存] 当前系统状态:")
                    for key, value in stats.items():
                        print(f"  - {key}: {value}")
                        
                elif key == ord('r'):
                    print("[重置] 正在重置系统...")
                    self.slam_system.reset()
                    self.slam_system.initialize_sample_equipment()
                    print("[重置] 系统已重置")
                    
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
        
        if self.cap:
            self.cap.release()
            
        if self.slam_system:
            self.slam_system.reset()
            
        if self.vibration_diagnosis:
            try:
                self.vibration_diagnosis.stop_capture()
            except Exception:
                pass
                
        cv2.destroyAllWindows()
        
        print("\n程序已退出")


def main():
    demo = IndustrialMaintenanceDemo(
        camera_id=0,
        camera_width=640,
        camera_height=480
    )
    demo.run()


if __name__ == "__main__":
    main()
