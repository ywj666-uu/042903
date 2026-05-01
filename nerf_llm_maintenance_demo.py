import cv2
import numpy as np
import sys
from pathlib import Path
import time

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.nerf import (
    DynamicSemanticMap,
    MultimodalFusionEngine,
    ThermalCameraSimulator
)

from src.llm import (
    MaintenanceAgent,
    AgentState,
    ActionStatus,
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
    Part,
    Fault,
    MaintenanceTask
)

from src.slam import (
    LightSLAM,
    OcclusionRenderer,
    CameraIntrinsics
)


class NeRFLLMMaintenanceSystem:
    MODES = {
        0: "NeRF建图与多模态融合",
        1: "LLM诊断与因果推理",
        2: "Agent自主维修",
        3: "综合展示"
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
        
        self._initialize_modules()
        
    def _initialize_modules(self):
        print("[初始化] 创建知识图谱...")
        self.kg = KnowledgeGraph()
        self.bom = BOMDatabase()
        
        self._create_sample_equipment()
        
        print("[初始化] 创建语义地图...")
        self.semantic_map = DynamicSemanticMap(
            min_bound=np.array([-2.0, -2.0, 0.0]),
            max_bound=np.array([2.0, 2.0, 5.0]),
            voxel_size=0.1
        )
        
        print("[初始化] 创建多模态融合引擎...")
        self.multimodal = MultimodalFusionEngine(
            camera_width=self.width,
            camera_height=self.height,
            use_thermal_simulator=True
        )
        
        print("[初始化] 创建LLM接口...")
        llm_config = LLMConfig(
            provider=LLMProvider.MOCK,
            model_name="industrial-llm-v1",
            temperature=0.3
        )
        
        print("[初始化] 创建维修Agent...")
        self.agent = MaintenanceAgent(
            self.kg,
            self.bom,
            llm_config,
            reasoning_mode=ReasoningMode.HYBRID
        )
        
        print("[初始化] 创建LLM聊天会话...")
        self.chat_session = LLMChatSession(llm_config)
        self.chat_session.set_prompt_mode('maintenance')
        
        print("[初始化] 创建SLAM系统...")
        self.camera_intrinsics = CameraIntrinsics(
            fx=500.0, fy=500.0,
            cx=self.width / 2,
            cy=self.height / 2
        )
        self.slam = LightSLAM(
            camera_intrinsics=self.camera_intrinsics
        )
        self.occlusion_renderer = OcclusionRenderer(
            camera_intrinsics=self.camera_intrinsics,
            slam_system=self.slam
        )
        
        self._sample_equipment_id = None
        
    def _create_sample_equipment(self):
        pump = Equipment(
            name="离心泵 CP-2024",
            model_number="CP-2024",
            manufacturer="IndustrialPumps Co.",
            rated_power_kw=7.5,
            description="工业级离心泵，用于流体输送系统"
        )
        pump_id = self.kg.add_entity(pump)
        
        motor = Component(
            name="驱动电机",
            equipment_id=pump_id,
            part_number="MOT-7.5KW",
            description="7.5kW三相异步电机",
            position_3d=(0.3, 0.0, 0.0),
            disassembly_order=1,
            assembly_order=4,
            difficulty_level=1
        )
        motor_id = self.kg.add_entity(motor)
        
        bearing = Component(
            name="轴承组件",
            equipment_id=pump_id,
            part_number="BEAR-6205",
            description="深沟球轴承，双列",
            position_3d=(0.15, 0.0, 0.0),
            disassembly_order=2,
            assembly_order=3,
            difficulty_level=2
        )
        bearing_id = self.kg.add_entity(bearing)
        
        impeller = Component(
            name="叶轮",
            equipment_id=pump_id,
            part_number="IMP-5BLD",
            description="5叶片离心式叶轮",
            position_3d=(0.0, 0.1, 0.0),
            disassembly_order=3,
            assembly_order=2,
            difficulty_level=2
        )
        impeller_id = self.kg.add_entity(impeller)
        
        seal = Component(
            name="机械密封",
            equipment_id=pump_id,
            part_number="SEAL-DBL",
            description="双端面机械密封",
            position_3d=(0.0, 0.0, 0.0),
            disassembly_order=4,
            assembly_order=1,
            difficulty_level=3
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
                "异常噪音",
                "润滑油金属颗粒"
            ],
            possible_causes=[
                "长期运行疲劳磨损",
                "润滑不足或污染",
                "轴不对中",
                "过载运行"
            ],
            affected_components=[bearing_id],
            recommended_actions=[
                "检查润滑油质量",
                "测量振动频谱",
                "检查轴承游隙",
                "准备更换轴承"
            ],
            estimated_repair_time=120.0
        )
        fault_id = self.kg.add_entity(bearing_fault)
        self.kg.add_relation_by_type(fault_id, bearing_id, RelationType.HAS_FAULT)
        
        pump_entry = BOMEntry(
            part_number="PUMP-CP2024",
            part_name="离心泵总成",
            quantity=1,
            level=0,
            disassembly_sequence=0,
            assembly_sequence=0,
            estimated_lifetime_hours=40000,
            mtbf_hours=10000
        )
        self.bom.add_part(pump_entry)
        
        for i, (comp, name) in enumerate([
            (motor, "电机"),
            (bearing, "轴承"),
            (impeller, "叶轮"),
            (seal, "密封")
        ]):
            entry = BOMEntry(
                part_number=comp.part_number,
                part_name=name,
                quantity=1,
                parent_part_number="PUMP-CP2024",
                level=1,
                disassembly_sequence=i + 1,
                assembly_sequence=4 - i,
                estimated_lifetime_hours=15000 - i * 2000,
                mtbf_hours=7500 - i * 1000
            )
            self.bom.add_part(entry)
            
        self._sample_equipment_id = pump_id
        
        self.agent.knowledge_llm.register_sensor_baseline(
            "temperature", 25.0, 55.0
        )
        self.agent.knowledge_llm.register_sensor_baseline(
            "vibration_rms", 0.0, 0.1
        )
        self.agent.knowledge_llm.register_sensor_baseline(
            "current_amps", 5.0, 15.0
        )
        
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
            0.8,
            (0, 255, 0),
            2
        )
        
        help_text = "'m' 切换模式 | 's' 模拟传感器异常 | 'a' Agent自动执行 | 'q' 退出"
        cv2.putText(
            frame,
            help_text,
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )
        
        return frame
        
    def _process_nerf_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        if np.random.random() < 0.1:
            x = np.random.randint(w // 4, w * 3 // 4)
            y = np.random.randint(h // 4, h * 3 // 4)
            temp = 55.0 + np.random.random() * 20.0
            
            self.multimodal.add_simulated_hotspot(
                x=x, y=y,
                radius=np.random.randint(30, 80),
                temperature=temp,
                duration=3.0
            )
            
            point_3d = np.array([
                (x - w / 2) / w * 4.0,
                (h / 2 - y) / h * 4.0,
                2.0 + np.random.random()
            ])
            
            voxel = self.semantic_map.get_or_create_voxel(point_3d)
            voxel.temperature = temp
            voxel.is_dynamic = True
            
        fusion_result, multimodal_frame = self.multimodal.process_frame(frame)
        
        display = frame.copy()
        
        thermal_h, thermal_w = h // 3, w // 3
        thermal_resized = cv2.resize(
            multimodal_frame.thermal_image,
            (thermal_w, thermal_h)
        )
        display[h - thermal_h - 10:h - 10, w - thermal_w - 10:w - 10] = thermal_resized
        
        cv2.putText(
            display,
            "热成像",
            (w - thermal_w, h - thermal_h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )
        
        if fusion_result.anomaly_regions:
            for anomaly in fusion_result.anomaly_regions:
                x, y = anomaly['x'], anomaly['y']
                cw, ch = anomaly['width'], anomaly['height']
                
                severity = anomaly['severity']
                if severity == 3:
                    color = (0, 0, 255)
                elif severity == 2:
                    color = (0, 165, 255)
                else:
                    color = (0, 255, 255)
                    
                cv2.rectangle(
                    display,
                    (x, y),
                    (x + cw, y + ch),
                    color,
                    2
                )
                
                label = f"{anomaly['type']}: {anomaly['max_temperature']:.1f}°C"
                cv2.putText(
                    display,
                    label,
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )
                
        map_stats = self.semantic_map.get_statistics()
        info_text = f"体素: {map_stats['total_voxels']} | 动态: {map_stats['dynamic_voxels']}"
        cv2.putText(
            display,
            info_text,
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )
        
        return display
        
    def _process_llm_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        display = frame.copy()
        
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (0, 150, 255), 1)
        
        llm_stats = self.agent.knowledge_llm.llm.get_stats()
        
        cv2.putText(
            display,
            "【LLM诊断系统】",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )
        
        cv2.putText(
            display,
            f"LLM请求: {llm_stats['total_requests']}",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )
        
        cv2.putText(
            display,
            f"推理模式: {self.agent.knowledge_llm.reasoning_mode.value}",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )
        
        recent_readings = self.agent.knowledge_llm.get_recent_sensor_readings(last_n_seconds=60)
        if recent_readings:
            cv2.putText(
                display,
                "【传感器数据】",
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )
            
            y_offset = 210
            sensor_types = set(r.sensor_type for r in recent_readings)
            for sensor_type in sensor_types:
                readings = [r for r in recent_readings if r.sensor_type == sensor_type]
                if readings:
                    latest = readings[-1]
                    status = "异常" if latest.is_anomaly else "正常"
                    status_color = (0, 0, 255) if latest.is_anomaly else (0, 255, 0)
                    
                    text = f"  {sensor_type}: {latest.value}{latest.unit} [{status}]"
                    cv2.putText(
                        display,
                        text,
                        (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        status_color,
                        1
                    )
                    y_offset += 20
                    
        agent_state = self.agent.state.value
        progress = self.agent._get_progress()
        
        cv2.putText(
            display,
            f"【Agent状态】{agent_state.upper()}",
            (20, y_offset + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 165, 0),
            1
        )
        
        if progress.get('status') == 'active':
            y_offset += 35
            cv2.putText(
                display,
                f"目标: {progress.get('goal_description', '未知')}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            y_offset += 20
            
            completed = progress.get('completed', 0)
            total = progress.get('total_actions', 0)
            percent = progress.get('percentage', 0)
            
            cv2.putText(
                display,
                f"进度: {completed}/{total} ({percent:.0f}%)",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1
            )
            
            bar_w = 200
            bar_h = 15
            bar_x = 20
            bar_y = y_offset + 10
            
            cv2.rectangle(
                display,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + bar_h),
                (50, 50, 50),
                -1
            )
            
            fill_w = int(bar_w * percent / 100)
            cv2.rectangle(
                display,
                (bar_x, bar_y),
                (bar_x + fill_w, bar_y + bar_h),
                (0, 255, 0),
                -1
            )
            
        cv2.putText(
            display,
            "按 's' 模拟传感器异常",
            (20, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )
        
        return display
        
    def _process_agent_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        display = frame.copy()
        
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(display, (10, 80), (w - 10, h - 10), (255, 165, 0), 1)
        
        cv2.putText(
            display,
            "【Agent自主维修系统】",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 165, 0),
            2
        )
        
        agent_state = self.agent.state
        progress = self.agent._get_progress()
        
        state_colors = {
            AgentState.IDLE: (200, 200, 200),
            AgentState.OBSERVING: (0, 255, 255),
            AgentState.DIAGNOSING: (0, 165, 255),
            AgentState.PLANNING: (255, 165, 0),
            AgentState.EXECUTING: (0, 255, 0),
            AgentState.MONITORING: (150, 150, 255),
            AgentState.ADAPTING: (255, 0, 255),
            AgentState.COMPLETED: (0, 255, 0),
            AgentState.ERROR: (0, 0, 255)
        }
        
        state_color = state_colors.get(agent_state, (200, 200, 200))
        cv2.putText(
            display,
            f"状态: {agent_state.value.upper()}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            state_color,
            2
        )
        
        current_action = self.agent.get_current_action()
        if current_action:
            y_offset = 170
            
            cv2.putText(
                display,
                "【当前动作】",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )
            y_offset += 25
            
            cv2.putText(
                display,
                f"  {current_action.description}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )
            y_offset += 20
            
            status_color = {
                ActionStatus.PENDING: (150, 150, 150),
                ActionStatus.IN_PROGRESS: (0, 255, 255),
                ActionStatus.COMPLETED: (0, 255, 0),
                ActionStatus.FAILED: (0, 0, 255),
                ActionStatus.SKIPPED: (150, 150, 150)
            }.get(current_action.status, (200, 200, 200))
            
            cv2.putText(
                display,
                f"  状态: {current_action.status.value}",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                status_color,
                1
            )
            y_offset += 20
            
            if current_action.required_tools:
                cv2.putText(
                    display,
                    f"  所需工具: {', '.join(current_action.required_tools)}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (200, 200, 200),
                    1
                )
                y_offset += 20
                
            if current_action.estimated_duration > 0:
                cv2.putText(
                    display,
                    f"  预计时间: {current_action.estimated_duration} 分钟",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (200, 200, 200),
                    1
                )
                
        alternatives = self.agent._alternative_strategies
        if alternatives:
            y_offset = 280
            cv2.putText(
                display,
                "【备选策略】",
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                1
            )
            y_offset += 25
            
            for i, strategy in enumerate(alternatives[:2]):
                cv2.putText(
                    display,
                    f"  方案 {i+1}: {strategy.title}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (200, 200, 200),
                    1
                )
                y_offset += 15
                
                cv2.putText(
                    display,
                    f"    置信度: {strategy.confidence_score:.0%} | 时间: {strategy.estimated_time_minutes}分钟",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (150, 150, 150),
                    1
                )
                y_offset += 15
                
        stats = self.agent.get_stats()
        cv2.putText(
            display,
            f"历史任务: {stats['goals_completed']}/{stats['total_goals']} | 执行动作: {stats['actions_executed']}",
            (20, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )
        
        cv2.putText(
            display,
            "按 'a' 启动Agent自动执行维修周期",
            (20, h - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )
        
        return display
        
    def _process_comprehensive_mode(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        display = frame.copy()
        
        if np.random.random() < 0.05:
            temp = 45.0 + np.random.random() * 25.0
            vib = 0.05 + np.random.random() * 0.1
            current = 10.0 + np.random.random() * 8.0
            
            self.agent.add_sensor_reading("temperature", temp, "°C")
            self.agent.add_sensor_reading("vibration_rms", vib, "g")
            self.agent.add_sensor_reading("current_amps", current, "A")
            
            point_3d = np.array([np.random.uniform(-1, 1), np.random.uniform(-1, 1), 2.0])
            voxel = self.semantic_map.get_or_create_voxel(point_3d)
            voxel.temperature = temp
            if temp > 55.0:
                voxel.is_dynamic = True
                
        fusion_result, _ = self.multimodal.process_frame(frame)
        
        if fusion_result.anomaly_regions:
            for anomaly in fusion_result.anomaly_regions:
                severity = anomaly['severity']
                color = (0, 0, 255) if severity == 3 else (0, 165, 255) if severity == 2 else (0, 255, 255)
                
                x, y = anomaly['x'], anomaly['y']
                cw, ch = anomaly['width'], anomaly['height']
                
                cv2.rectangle(display, (x, y), (x + cw, y + ch), color, 2)
                
                label = f"{anomaly['type']}: {anomaly['max_temperature']:.0f}°C"
                cv2.putText(
                    display,
                    label,
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )
                
        agent_state = self.agent.state.value
        progress = self.agent._get_progress()
        
        info_panel_h = 120
        cv2.rectangle(
            display,
            (10, h - info_panel_h - 10),
            (w - 10, h - 10),
            (0, 0, 0),
            -1
        )
        cv2.rectangle(
            display,
            (10, h - info_panel_h - 10),
            (w - 10, h - 10),
            (0, 150, 255),
            1
        )
        
        sensor_summary = ""
        recent_readings = self.agent.knowledge_llm.get_recent_sensor_readings(last_n_seconds=60)
        if recent_readings:
            sensor_types = set(r.sensor_type for r in recent_readings)
            parts = []
            for st in sensor_types:
                readings = [r for r in recent_readings if r.sensor_type == st]
                if readings:
                    latest = readings[-1]
                    status = "!" if latest.is_anomaly else ""
                    parts.append(f"{st}: {latest.value:.1f}{status}")
            sensor_summary = " | ".join(parts)
            
        cv2.putText(
            display,
            f"传感器: {sensor_summary}",
            (20, h - info_panel_h + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1
        )
        
        cv2.putText(
            display,
            f"Agent状态: {agent_state.upper()}",
            (20, h - info_panel_h + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 165, 0),
            1
        )
        
        if progress.get('status') == 'active':
            completed = progress.get('completed', 0)
            total = progress.get('total_actions', 0)
            percent = progress.get('percentage', 0)
            
            cv2.putText(
                display,
                f"维修进度: {completed}/{total} ({percent:.0f}%)",
                (20, h - info_panel_h + 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1
            )
            
            bar_w = 300
            bar_h = 10
            bar_x = 20
            bar_y = h - info_panel_h + 85
            
            cv2.rectangle(
                display,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + bar_h),
                (50, 50, 50),
                -1
            )
            
            fill_w = int(bar_w * percent / 100)
            cv2.rectangle(
                display,
                (bar_x, bar_y),
                (bar_x + fill_w, bar_y + bar_h),
                (0, 255, 0),
                -1
            )
            
        map_stats = self.semantic_map.get_statistics()
        cv2.putText(
            display,
            f"语义地图: {map_stats['total_voxels']} 体素 | {map_stats['dynamic_voxels']} 动态",
            (w // 2, h - info_panel_h + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 255),
            1
        )
        
        return display
        
    def run(self):
        print("=" * 70)
        print("NeRF + LLM 驱动的智能维修系统")
        print("=" * 70)
        print()
        print("【核心技术模块】")
        print("  1. 神经辐射场(NeRF) - 替代传统点云建图")
        print("     - 哈希编码的轻量级实现")
        print("     - 动态语义地图，包含温度、形变等物理属性")
        print("     - 虚拟指引自动贴合形变表面")
        print()
        print("  2. 多模态融合 - 可见光+红外热成像")
        print("     - 实时温度场重建")
        print("     - 热点区域自动检测")
        print("     - 融合可视化")
        print()
        print("  3. 工业大模型(LLM) - 接入知识图谱")
        print("     - 基于BOM数据的标准流程生成")
        print("     - 传感器数据因果推理")
        print("     - 混合推理模式(规则+LLM)")
        print()
        print("  4. Agent自主决策 - 从脚本到智能体")
        print("     - 环境感知与诊断")
        print("     - 维修计划制定")
        print("     - 受阻时自动生成备选策略")
        print()
        print("【操作说明】")
        print("  'm' - 切换工作模式")
        print("  's' - 模拟传感器异常数据")
        print("  'a' - 启动Agent自动执行维修周期")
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
                    display = self._process_nerf_mode(display)
                elif self.current_mode == 1:
                    display = self._process_llm_mode(display)
                elif self.current_mode == 2:
                    display = self._process_agent_mode(display)
                else:
                    display = self._process_comprehensive_mode(display)
                    
                cv2.imshow("NeRF-LLM 智能维修系统", display)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    print("\n[用户] 退出程序")
                    break
                    
                elif key == ord('m'):
                    self.next_mode()
                    
                elif key == ord('s'):
                    print("[模拟] 注入传感器异常数据...")
                    self.agent.add_sensor_reading(
                        "temperature",
                        65.0 + np.random.random() * 15.0,
                        "°C"
                    )
                    self.agent.add_sensor_reading(
                        "vibration_rms",
                        0.15 + np.random.random() * 0.1,
                        "g"
                    )
                    
                elif key == ord('a'):
                    if self.agent.state == AgentState.IDLE:
                        print("[Agent] 启动自动维修周期...")
                        
                        result = self.agent.run_maintenance_cycle(
                            equipment_id=self._sample_equipment_id,
                            user_description="设备温度异常升高，伴有异常振动"
                        )
                        
                        print(f"[Agent] 维修周期完成")
                        print(f"  状态: {result['final_state']}")
                        print(f"  执行动作数: {len(result['actions_executed'])}")
                        
                        for i, action_info in enumerate(result['actions_executed']):
                            action = action_info['action']
                            print(f"    {i+1}. {action.description} - {action.status.value}")
                    else:
                        print(f"[Agent] 当前状态: {self.agent.state.value}，正在执行下一步...")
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
            
        self.agent.reset()
        
        cv2.destroyAllWindows()
        
        print("\n程序已退出")
        
        stats = self.agent.get_stats()
        print(f"\n【运行统计】")
        print(f"  完成任务: {stats['goals_completed']}/{stats['total_goals']}")
        print(f"  执行动作: {stats['actions_executed']}")
        print(f"  LLM请求: {stats['knowledge_llm_stats']['llm_stats']['total_requests']}")


def main():
    system = NeRFLLMMaintenanceSystem(
        camera_id=0,
        width=640,
        height=480
    )
    system.run()


if __name__ == "__main__":
    main()
