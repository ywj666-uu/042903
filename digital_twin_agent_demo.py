import cv2
import numpy as np
import sys
from pathlib import Path
import time

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.gaussian_splatting import (
    GaussianScene,
    Gaussian4D,
    GaussianSplattingRenderer,
    RenderingSettings,
    DigitalTwin
)

from src.embodied_ai import (
    Finger,
    HandSide,
    FingerState,
    HandState,
    HapticGloveInterface,
    EmbodiedInstructionGenerator,
    EmbodiedAction
)

from src.blockchain import (
    RecordType,
    VerificationStatus,
    ChainRecord,
    MaintenanceSession,
    BlockchainLedger,
    EquipmentHealthArchive
)

from src.llm import (
    MaintenanceAgent,
    AgentState,
    ReasoningMode,
    LLMChatSession,
    LLMConfig,
    LLMProvider
)

from src.knowledge_graph import (
    KnowledgeGraph,
    BOMDatabase,
    EntityType,
    RelationType,
    Equipment,
    Component,
    Fault,
    MaintenanceTask
)


class DigitalTwinAgentSystem:
    MODES = {
        0: "4D-GS 数字孪生 (热胀冷缩实时捕捉)",
        1: "具身AI操作指引 (力反馈+扭矩指令)",
        2: "区块链存证 (维修过程上链)",
        3: "综合展示 (长春2026工业版)"
    }

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480
    ):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        
        self.cap = None
        self.running = False
        self.current_mode = 0
        
        self._initialize_all_modules()
        
    def _initialize_all_modules(self):
        print("[初始化] 创建4D-GS数字孪生系统...")
        self.renderer = GaussianSplattingRenderer()
        self.renderer.set_resolution(self.width, self.height)
        self.digital_twin = DigitalTwin(self.renderer)
        
        print("[初始化] 创建立方体泵设备模型...")
        self._equipment_id = "PUMP-CP2024-001"
        self.digital_twin.create_twin_from_equipment(
            "pump",
            center_position=np.array([0.0, 0.0, 2.0]),
            scale=1.0,
            equipment_id=self._equipment_id
        )
        
        print("[初始化] 创建力反馈手套接口...")
        self.glove = HapticGloveInterface(use_simulation=True)
        
        print("[初始化] 创建具身指令生成器...")
        self.embodied_generator = EmbodiedInstructionGenerator(self.glove)
        
        print("[初始化] 创建区块链存证系统...")
        self.blockchain = BlockchainLedger()
        self.blockchain.set_operator("TECH-001-长春")
        self.blockchain.set_location("一汽-长春工厂-车间A")
        
        self.health_archive = EquipmentHealthArchive()
        
        print("[初始化] 创建知识图谱...")
        self.kg = KnowledgeGraph()
        self.bom = BOMDatabase()
        self._create_sample_knowledge_graph()
        
        print("[初始化] 创建MaintenanceAgent...")
        llm_config = LLMConfig(
            provider=LLMProvider.MOCK,
            model_name="industrial-llm-v1.0",
            temperature=0.3
        )
        self.agent = MaintenanceAgent(
            self.kg,
            self.bom,
            llm_config,
            reasoning_mode=ReasoningMode.HYBRID
        )
        
        self._camera_pose = np.eye(4)
        
        self._frame_count = 0
        self._last_update = time.time()
        
    def _create_sample_knowledge_graph(self):
        pump = Equipment(
            name="离心泵 CP-2024",
            model_number="CP-2024",
            manufacturer="长春泵业有限公司",
            rated_power_kw=7.5,
            description="一汽车间专用离心泵"
        )
        pump_id = self.kg.add_entity(pump)
        
        motor = Component(
            name="驱动电机",
            equipment_id=pump_id,
            part_number="MOT-7.5KW",
            disassembly_order=1,
            assembly_order=4
        )
        motor_id = self.kg.add_entity(motor)
        
        bearing = Component(
            name="轴承组件",
            equipment_id=pump_id,
            part_number="BEAR-6205",
            disassembly_order=2,
            assembly_order=3
        )
        bearing_id = self.kg.add_entity(bearing)
        
        impeller = Component(
            name="叶轮",
            equipment_id=pump_id,
            part_number="IMP-5BLD",
            disassembly_order=3,
            assembly_order=2
        )
        impeller_id = self.kg.add_entity(impeller)
        
        seal = Component(
            name="机械密封",
            equipment_id=pump_id,
            part_number="SEAL-DBL",
            disassembly_order=4,
            assembly_order=1
        )
        seal_id = self.kg.add_entity(seal)
        
        self.kg.add_relation_by_type(pump_id, motor_id, RelationType.CONTAINS)
        self.kg.add_relation_by_type(pump_id, bearing_id, RelationType.CONTAINS)
        self.kg.add_relation_by_type(pump_id, impeller_id, RelationType.CONTAINS)
        self.kg.add_relation_by_type(pump_id, seal_id, RelationType.CONTAINS)
        
        bearing_fault = Fault(
            name="轴承磨损故障",
            fault_code="F001",
            severity=3,
            typical_symptoms=[
                "异常振动",
                "轴承温度升高",
                "异常噪音"
            ],
            possible_causes=[
                "长期运行疲劳",
                "润滑不足",
                "轴不对中"
            ],
            affected_components=[bearing_id],
            recommended_actions=[
                "检查润滑油",
                "测量振动频谱",
                "更换轴承"
            ],
            estimated_repair_time=120.0
        )
        fault_id = self.kg.add_entity(bearing_fault)
        self.kg.add_relation_by_type(fault_id, bearing_id, RelationType.HAS_FAULT)
        
    def initialize_camera(self) -> bool:
        print(f"[初始化] 打开摄像头 {self.camera_id}...")
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            print(f"错误: 无法打开摄像头 {self.camera_id}")
            return False
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        print(f"[初始化] 摄像头分辨率: {int(actual_w)} x {int(actual_h)}")
        
        return True
        
    def next_mode(self):
        self.current_mode = (self.current_mode + 1) % len(self.MODES)
        print(f"[模式切换] {self.MODES[self.current_mode]}")
        
    def _draw_mode_info(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        cv2.rectangle(frame, (10, 10), (w - 10, 70), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (w - 10, 70), (0, 150, 255), 2)
        
        mode_name = self.MODES[self.current_mode]
        cv2.putText(
            frame,
            f"[模式 {self.current_mode + 1}] {mode_name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        help_text = "'m'切换模式 | 's'模拟传感器异常 | 'r'开始维修会话 | 'e'结束会话 | 'q'退出"
        cv2.putText(
            frame,
            help_text,
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )
        
        return frame
        
    def _update_digital_twin(self):
        current_time = time.time()
        dt = current_time - self._last_update
        self._last_update = current_time
        
        self._frame_count += 1
        
        heat_sources = []
        if self._frame_count % 30 == 0:
            base_temp = 30.0 + np.sin(self._frame_count * 0.01) * 10.0
            
            heat_sources = [
                {
                    'center': np.array([0.3, 0.0, 2.0]),
                    'radius': 0.3,
                    'temperature': base_temp + 15.0
                },
                {
                    'center': np.array([0.15, 0.0, 2.0]),
                    'radius': 0.2,
                    'temperature': base_temp + 20.0
                }
            ]
            
            self.digital_twin.update_twin_state(heat_sources=heat_sources)
            
            if self.blockchain.get_active_session():
                deformations = self.digital_twin.get_deformation_report()
                
                for def_info in deformations['details']:
                    if def_info['severity'] >= 2:
                        self.blockchain.record_deformation(
                            gaussian_id=def_info['gaussian_id'],
                            scale_change=def_info['scale_change_percent'],
                            temperature_change=def_info['temperature_change'],
                            severity=def_info['severity']
                        )
                        
    def _process_digital_twin_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        self._update_digital_twin()
        
        self._camera_pose = np.eye(4)
        self._camera_pose[:3, 3] = np.array([0.0, 0.0, -0.5])
        
        display = self.digital_twin.render(
            self._camera_pose,
            background=frame,
            show_overlay=True
        )
        
        deform_report = self.digital_twin.get_deformation_report()
        
        info_text = f"形变告警: {deform_report['by_severity']['critical'] + deform_report['by_severity']['warning']}"
        cv2.putText(
            display,
            info_text,
            (20, h - 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )
        
        stats = self.digital_twin.get_statistics()
        cv2.putText(
            display,
            f"高斯数量: {stats['total_gaussians']} | 运行时间: {stats['elapsed_time']:.0f}s",
            (20, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 150, 150),
            1
        )
        
        return display
        
    def _process_embodied_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        display = frame.copy()
        
        if self._frame_count % 60 == 0:
            thumb_flex = 0.3 + np.random.random() * 0.2
            index_flex = 0.5 + np.random.random() * 0.3
            
            self.glove.set_hand_pose(
                HandSide.RIGHT,
                wrist_position=np.array([0.5, 0.5, 0.5]),
                wrist_rotation=np.array([0.0, 0.0, 0.0]),
                finger_flexions=[thumb_flex, index_flex, 0.3, 0.2, 0.1]
            )
            
            self.glove.update()
            
        grip_started, grip_released = self.glove.detect_grip_event(HandSide.RIGHT)
        
        if grip_started:
            print("[具身AI] 检测到抓取动作")
            
            if self.blockchain.get_active_session():
                self.blockchain.record_haptic_feedback(
                    hand_side="右",
                    finger="全部",
                    force=0.6,
                    vibration_frequency=80.0
                )
                
        if grip_released:
            print("[具身AI] 检测到释放动作")
            
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (255, 165, 0), 1)
        
        cv2.putText(
            display,
            "【具身AI操作指引】",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 165, 0),
            2
        )
        
        glove_stats = self.glove.get_statistics()
        right_hand = self.glove.right_hand
        
        cv2.putText(
            display,
            f"右手握力: {right_hand.grip_strength:.2f}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255) if right_hand.grip_strength > 0.5 else (200, 200, 200),
            1
        )
        
        finger_names = ['拇指', '食指', '中指', '无名指', '小指']
        y_offset = 165
        for i, finger in enumerate(right_hand.fingers):
            status = "接触" if finger.is_touching else "空闲"
            color = (0, 255, 0) if finger.is_touching else (150, 150, 150)
            
            cv2.putText(
                display,
                f"{finger_names[i]}: 弯曲{finger.flexion:.0%} | 力{finger.force_normal:.2f} | {status}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )
            y_offset += 20
            
        if self._frame_count % 180 == 0:
            actions = self.embodied_generator.generate_embodied_instructions(
                "更换轴承",
                context={
                    'target_position': [0.0, 0.0, 2.0],
                    'equipment_id': self._equipment_id
                }
            )
            
            if actions:
                print(f"[具身AI] 生成 {len(actions)} 个具身操作指令")
                for i, action in enumerate(actions[:3]):
                    print(f"  {i+1}. {action.action_type}: {action.instructions[:50]}...")
                    
        y_offset += 10
        cv2.putText(
            display,
            "【模拟指令示例】",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )
        y_offset += 20
        
        instructions = [
            "1. 抓取工具 → 握力0.7，扭矩0.5N·m",
            "2. 对准轴承位置 → 施力角度45°",
            "3. 拉出旧轴承 → 拉力0.8kN",
            "4. 压入新轴承 → 压力1.2kN"
        ]
        
        for inst in instructions:
            cv2.putText(
                display,
                inst,
                (30, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            y_offset += 18
            
        return display
        
    def _process_blockchain_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        display = frame.copy()
        
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (128, 0, 128), 1)
        
        cv2.putText(
            display,
            "【区块链存证系统】",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (128, 0, 255),
            2
        )
        
        stats = self.blockchain.get_statistics()
        
        active_session = self.blockchain.get_active_session()
        
        if active_session:
            cv2.putText(
                display,
                f"【活跃会话】",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )
            
            cv2.putText(
                display,
                f"会话ID: {active_session.session_id[:20]}...",
                (30, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            
            cv2.putText(
                display,
                f"设备ID: {active_session.equipment_id}",
                (30, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            
            cv2.putText(
                display,
                f"记录数: {len(active_session.records)}",
                (30, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1
            )
            
            cv2.putText(
                display,
                f"运行时间: {active_session.get_duration():.1f}秒",
                (30, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            
            progress = active_session.get_progress()
            bar_w = 200
            bar_h = 10
            bar_x = 30
            bar_y = 235
            
            cv2.rectangle(
                display,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + bar_h),
                (50, 50, 50),
                -1
            )
            
            fill_w = int(bar_w * progress)
            cv2.rectangle(
                display,
                (bar_x, bar_y),
                (bar_x + fill_w, bar_y + bar_h),
                (0, 255, 0),
                -1
            )
            
            cv2.putText(
                display,
                f"进度: {progress:.0%}",
                (bar_x + bar_w + 10, bar_y + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            
        else:
            cv2.putText(
                display,
                "当前无活跃维修会话",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (150, 150, 150),
                1
            )
            
            cv2.putText(
                display,
                "按 'r' 键开始新的维修会话",
                (30, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1
            )
            
        cv2.putText(
            display,
            f"历史会话数: {stats['total_sessions']}",
            (20, h - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 150, 150),
            1
        )
        
        cv2.putText(
            display,
            f"验证会话数: {stats['verified_sessions']}",
            (20, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )
        
        cv2.putText(
            display,
            f"操作员: {stats['operator_id']} | 位置: {stats['location']}",
            (w // 2, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        return display
        
    def _process_comprehensive_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        self._update_digital_twin()
        
        self._camera_pose = np.eye(4)
        self._camera_pose[:3, 3] = np.array([0.0, 0.0, -0.5])
        
        display = self.digital_twin.render(
            self._camera_pose,
            background=frame,
            show_overlay=True
        )
        
        if self._frame_count % 120 == 0:
            temp_value = 45.0 + np.random.random() * 20.0
            vib_value = 0.1 + np.random.random() * 0.15
            current_value = 10.0 + np.random.random() * 5.0
            
            self.agent.add_sensor_reading("temperature", temp_value, "°C")
            self.agent.add_sensor_reading("vibration_rms", vib_value, "g")
            self.agent.add_sensor_reading("current_amps", current_value, "A")
            
            if self.blockchain.get_active_session():
                is_anomaly = temp_value > 55.0 or vib_value > 0.15
                self.blockchain.record_sensor_data(
                    "temperature",
                    temp_value,
                    "°C",
                    is_anomaly=is_anomaly
                )
                
        panel_h = 110
        cv2.rectangle(
            display,
            (10, h - panel_h - 10),
            (w - 10, h - 10),
            (0, 0, 0),
            -1
        )
        cv2.rectangle(
            display,
            (10, h - panel_h - 10),
            (w - 10, h - 10),
            (0, 150, 255),
            1
        )
        
        agent_state = self.agent.state.value
        active_session = self.blockchain.get_active_session()
        
        cv2.putText(
            display,
            f"【长春2026工业版 - 综合状态】",
            (20, h - panel_h + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )
        
        state_colors = {
            'idle': (150, 150, 150),
            'observing': (0, 255, 255),
            'diagnosing': (255, 165, 0),
            'planning': (0, 0, 255),
            'executing': (0, 255, 0),
            'completed': (0, 255, 0),
            'error': (0, 0, 255)
        }
        state_color = state_colors.get(agent_state, (150, 150, 150))
        
        cv2.putText(
            display,
            f"Agent状态: {agent_state.upper()}",
            (20, h - panel_h + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            state_color,
            1
        )
        
        session_status = "活跃" if active_session else "空闲"
        session_color = (0, 255, 0) if active_session else (150, 150, 150)
        cv2.putText(
            display,
            f"区块链会话: {session_status}",
            (w // 2 - 50, h - panel_h + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            session_color,
            1
        )
        
        deform_report = self.digital_twin.get_deformation_report()
        critical = deform_report['by_severity']['critical']
        warning = deform_report['by_severity']['warning']
        
        deform_color = (0, 0, 255) if critical > 0 else (0, 165, 255) if warning > 0 else (0, 255, 0)
        cv2.putText(
            display,
            f"4D-GS形变告警: 严重{critical} | 警告{warning}",
            (20, h - panel_h + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            deform_color,
            1
        )
        
        stats = self.agent.get_stats()
        cv2.putText(
            display,
            f"完成任务: {stats['goals_completed']}/{stats['total_goals']}",
            (20, h - panel_h + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        cv2.putText(
            display,
            f"设备: {self._equipment_id} | 长春一汽车间",
            (w // 2 - 50, h - panel_h + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        return display
        
    def run(self):
        print("=" * 70)
        print("4D-GS + 具身AI + 区块链 智能维修系统")
        print("长春2026工业版")
        print("=" * 70)
        print()
        print("【核心技术模块】")
        print("  1. 4D-GS (四维高斯溅射)")
        print("     - 实时捕捉设备热胀冷缩与形变")
        print("     - 随时间演化的动态数字孪生体")
        print("     - 长春老工业设备数字化改造")
        print()
        print("  2. 具身AI + 端侧多模态大模型")
        print("     - 力反馈手套数据集成")
        print("     - 生成包含施力角度与扭矩的具身化指令")
        print("     - Qwen-VL等端侧模型适配")
        print()
        print("  3. 区块链存证")
        print("     - AR维修过程实时上链")
        print("     - 不可篡改的设备全生命周期健康档案")
        print("     - 老工业基地数字化转型可信底座")
        print()
        print("【操作说明】")
        print("  'm' - 切换工作模式")
        print("  's' - 模拟传感器异常数据")
        print("  'r' - 开始区块链维修会话")
        print("  'e' - 结束维修会话并验证")
        print("  'a' - 启动Agent自动维修周期")
        print("  'q' / 'ESC' - 退出程序")
        print("=" * 70)
        print()
        
        if not self.initialize_camera():
            print("初始化失败，程序退出")
            return
            
        self.running = True
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    continue
                    
                frame = cv2.flip(frame, 1)
                
                display = self._draw_mode_info(frame.copy())
                
                if self.current_mode == 0:
                    display = self._process_digital_twin_mode(display)
                elif self.current_mode == 1:
                    display = self._process_embodied_mode(display)
                elif self.current_mode == 2:
                    display = self._process_blockchain_mode(display)
                else:
                    display = self._process_comprehensive_mode(display)
                    
                cv2.imshow("数字孪生Agent系统 - 长春2026工业版", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    print("\n[用户] 退出程序")
                    break
                    
                elif key == ord('m'):
                    self.next_mode()
                    
                elif key == ord('s'):
                    print("[模拟] 注入传感器异常数据...")
                    
                    temp = 60.0 + np.random.random() * 15.0
                    vib = 0.15 + np.random.random() * 0.1
                    
                    self.agent.add_sensor_reading("temperature", temp, "°C")
                    self.agent.add_sensor_reading("vibration_rms", vib, "g")
                    
                    if self.blockchain.get_active_session():
                        self.blockchain.record_sensor_data(
                            "temperature",
                            temp,
                            "°C",
                            is_anomaly=True
                        )
                        
                    print(f"  温度: {temp:.1f}°C, 振动: {vib:.3f}g")
                    
                elif key == ord('r'):
                    if not self.blockchain.get_active_session():
                        print("[区块链] 开始维修会话...")
                        session = self.blockchain.start_maintenance_session(
                            equipment_id=self._equipment_id,
                            equipment_model="CP-2024",
                            task_description="轴承预防性维护 - 长春一汽车间A"
                        )
                        print(f"  会话ID: {session.session_id}")
                    else:
                        print("[区块链] 已有活跃会话，请先结束")
                        
                elif key == ord('e'):
                    if self.blockchain.get_active_session():
                        print("[区块链] 结束维修会话...")
                        session = self.blockchain.end_maintenance_session()
                        
                        if session:
                            print(f"  会话哈希: {session.session_hash[:16]}...")
                            print(f"  已验证: {session.is_verified}")
                            print(f"  记录数: {len(session.records)}")
                            
                            self.health_archive.add_health_record(
                                equipment_id=self._equipment_id,
                                timestamp=time.time(),
                                health_score=0.85,
                                sensors={
                                    'temperature': 35.0,
                                    'vibration': 0.05
                                },
                                session_id=session.session_id,
                                notes="预防性维护完成"
                            )
                    else:
                        print("[区块链] 没有活跃会话")
                        
                elif key == ord('a'):
                    if self.agent.state == AgentState.IDLE:
                        print("[Agent] 启动自动维修周期...")
                        
                        if not self.blockchain.get_active_session():
                            self.blockchain.start_maintenance_session(
                                equipment_id=self._equipment_id,
                                equipment_model="CP-2024",
                                task_description="Agent自动诊断与维修"
                            )
                            
                        result = self.agent.run_maintenance_cycle(
                            equipment_id=self._equipment_id,
                            user_description="设备温度异常，需要检查轴承"
                        )
                        
                        print(f"  最终状态: {result['final_state']}")
                        
                        if self.blockchain.get_active_session():
                            self.blockchain.end_maintenance_session()
                    else:
                        print(f"[Agent] 当前状态: {self.agent.state.value}")
                        action, complete = self.agent.execute_next_action()
                        if action:
                            print(f"  执行: {action.description} - {action.status.value}")
                            
        except KeyboardInterrupt:
            print("\n程序被用户中断")
        except Exception as e:
            print(f"运行时错误: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()
            
    def stop(self):
        self.running = False
        
        if self.cap:
            self.cap.release()
            
        if self.blockchain.get_active_session():
            self.blockchain.end_maintenance_session()
            
        cv2.destroyAllWindows()
        
        print("\n程序已退出")
        
        stats = self.blockchain.get_statistics()
        print(f"\n【运行统计】")
        print(f"  区块链会话数: {stats['total_sessions']}")
        print(f"  验证会话数: {stats['verified_sessions']}")
        
        agent_stats = self.agent.get_stats()
        print(f"  Agent完成任务: {agent_stats['goals_completed']}/{agent_stats['total_goals']}")
        
        twin_stats = self.digital_twin.get_statistics()
        print(f"  4D-GS高斯数量: {twin_stats['total_gaussians']}")


def main():
    system = DigitalTwinAgentSystem(
        camera_id=0,
        width=640,
        height=480
    )
    system.run()


if __name__ == "__main__":
    main()
