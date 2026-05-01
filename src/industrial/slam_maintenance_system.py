import cv2
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
import time

from src.slam.feature_extractor import FeatureExtractor, FeatureType
from src.slam.frame import CameraIntrinsics, SE3Pose, Frame
from src.slam.visual_odometry import LightSLAM
from src.slam.occlusion_renderer import (
    OcclusionRenderer,
    VirtualObject,
    DepthMap
)

from src.knowledge_graph.entities import (
    EntityType,
    RelationType,
    Equipment,
    Component,
    Part,
    Tool,
    Fault,
    MaintenanceTask
)
from src.knowledge_graph.knowledge_graph import (
    BOMDatabase,
    BOMEntry,
    KnowledgeGraph,
    MaintenancePath,
    MaintenancePathGenerator
)

from src.visualization.fault_visualizer import (
    OpticalFlowAnalyzer,
    ThermalAnalyzer,
    InternalFaultVisualizer
)


@dataclass
class MaintenanceMode:
    VISUALIZATION = "visualization"
    DIAGNOSIS = "diagnosis"
    MAINTENANCE_GUIDE = "maintenance_guide"
    SLAM_MAPPING = "slam_mapping"


@dataclass
class SystemState:
    current_mode: str = MaintenanceMode.VISUALIZATION
    
    slam_tracking: bool = False
    slam_initialized: bool = False
    
    knowledge_graph_loaded: bool = False
    bom_loaded: bool = False
    
    equipment_identified: bool = False
    current_equipment_id: str = ""
    
    fault_detected: bool = False
    current_fault_id: str = ""
    
    maintenance_path_generated: bool = False
    current_maintenance_step: int = 0
    
    last_update_time: float = field(default_factory=time.time)


class SLAMMaintenanceSystem:
    MODE_NAMES = {
        MaintenanceMode.VISUALIZATION: "可视化模式",
        MaintenanceMode.DIAGNOSIS: "故障诊断模式",
        MaintenanceMode.MAINTENANCE_GUIDE: "维修指引模式",
        MaintenanceMode.SLAM_MAPPING: "SLAM建图模式"
    }

    def __init__(
        self,
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fx: float = 500.0,
        camera_fy: float = 500.0
    ):
        self.camera_width = camera_width
        self.camera_height = camera_height
        
        self.camera_intrinsics = CameraIntrinsics(
            fx=camera_fx,
            fy=camera_fy,
            cx=camera_width / 2,
            cy=camera_height / 2
        )
        
        self.state = SystemState()
        
        self._initialize_slam_modules()
        self._initialize_knowledge_modules()
        self._initialize_visualization_modules()
        
        self._frame_count = 0
        self._fps = 0
        self._fps_start_time = time.time()
        
    def _initialize_slam_modules(self):
        self.feature_extractor = FeatureExtractor(
            feature_type=FeatureType.ORB,
            max_features=2000,
            scale_factor=1.2,
            nlevels=8
        )
        
        self.slam = LightSLAM(
            camera_intrinsics=self.camera_intrinsics,
            min_features=100,
            max_features=2000
        )
        
        self.occlusion_renderer = OcclusionRenderer(
            camera_intrinsics=self.camera_intrinsics,
            slam_system=self.slam
        )
        
    def _initialize_knowledge_modules(self):
        self.knowledge_graph = KnowledgeGraph()
        self.bom_database = BOMDatabase()
        self.path_generator: Optional[MaintenancePathGenerator] = None
        self.current_maintenance_path: Optional[MaintenancePath] = None
        
    def _initialize_visualization_modules(self):
        self.optical_flow = OpticalFlowAnalyzer(
            window_size=15,
            max_level=3
        )
        
        self.thermal_analyzer = ThermalAnalyzer(
            min_temperature=20.0,
            max_temperature=80.0,
            colormap='jet',
            alpha=0.5
        )
        
        self.fault_visualizer = InternalFaultVisualizer(
            vibration_intensity_weight=0.5,
            temperature_weight=0.5,
            alpha=0.6
        )
        
    def _update_fps(self):
        self._frame_count += 1
        current_time = time.time()
        
        if current_time - self._fps_start_time >= 1.0:
            self._fps = self._frame_count
            self._frame_count = 0
            self._fps_start_time = current_time
            
    def initialize_sample_equipment(self):
        pump_equipment = Equipment(
            name="离心泵 PUMP-001",
            model_number="CP-2024",
            manufacturer="IndustrialPumps Co.",
            rated_power_kw=7.5,
            description="工业级离心泵，用于流体输送"
        )
        
        pump_id = self.knowledge_graph.add_entity(pump_equipment)
        
        impeller = Component(
            name="叶轮组件",
            equipment_id=pump_id,
            part_number="IMP-001",
            description="离心式叶轮，5叶片设计",
            position_3d=(0.0, 0.1, 0.0),
            size_3d=(0.2, 0.3, 0.2),
            disassembly_order=2,
            assembly_order=3,
            difficulty_level=2
        )
        impeller_id = self.knowledge_graph.add_entity(impeller)
        
        seal = Component(
            name="机械密封",
            equipment_id=pump_id,
            part_number="SEAL-001",
            description="双端面机械密封",
            position_3d=(0.0, 0.0, 0.0),
            size_3d=(0.1, 0.1, 0.1),
            disassembly_order=1,
            assembly_order=4,
            difficulty_level=3
        )
        seal_id = self.knowledge_graph.add_entity(seal)
        
        bearing = Component(
            name="轴承组",
            equipment_id=pump_id,
            part_number="BEAR-001",
            description="深沟球轴承组",
            position_3d=(0.2, 0.0, 0.0),
            size_3d=(0.15, 0.15, 0.15),
            disassembly_order=3,
            assembly_order=2,
            difficulty_level=2
        )
        bearing_id = self.knowledge_graph.add_entity(bearing)
        
        motor = Component(
            name="驱动电机",
            equipment_id=pump_id,
            part_number="MOTOR-7.5KW",
            description="7.5kW三相异步电机",
            position_3d=(0.3, 0.0, 0.0),
            size_3d=(0.3, 0.4, 0.3),
            disassembly_order=4,
            assembly_order=1,
            difficulty_level=1
        )
        motor_id = self.knowledge_graph.add_entity(motor)
        
        self.knowledge_graph.add_relation_by_type(pump_id, impeller_id, RelationType.CONTAINS)
        self.knowledge_graph.add_relation_by_type(pump_id, seal_id, RelationType.CONTAINS)
        self.knowledge_graph.add_relation_by_type(pump_id, bearing_id, RelationType.CONTAINS)
        self.knowledge_graph.add_relation_by_type(pump_id, motor_id, RelationType.CONTAINS)
        
        bearing_fault = Fault(
            name="轴承磨损",
            fault_code="F001",
            severity=3,
            typical_symptoms=[
                "异常噪音",
                "轴承温度升高",
                "震动加剧",
                "润滑油变色"
            ],
            possible_causes=[
                "长时间运行疲劳",
                "润滑不良",
                "轴不对中",
                "过载运行"
            ],
            affected_components=[bearing_id],
            recommended_actions=[
                "检查润滑系统",
                "测量震动频谱",
                "检查轴承游隙",
                "更换轴承"
            ],
            estimated_repair_time=120.0,
            description="轴承因磨损导致的性能下降故障"
        )
        fault_id = self.knowledge_graph.add_entity(bearing_fault)
        
        self.knowledge_graph.add_relation_by_type(fault_id, bearing_id, RelationType.HAS_FAULT)
        
        wrench = Tool(
            name="活动扳手",
            tool_type="wrench",
            size="10-32mm",
            recommended_for=["bearing", "seal", "impeller"],
            safety_instructions=["选择合适尺寸", "避免过度用力"]
        )
        wrench_id = self.knowledge_graph.add_entity(wrench)
        
        screwdriver = Tool(
            name="十字螺丝刀",
            tool_type="screwdriver",
            size="PH2",
            recommended_for=["motor", "cover"],
            safety_instructions=["注意绝缘"]
        )
        screwdriver_id = self.knowledge_graph.add_entity(screwdriver)
        
        self._initialize_sample_bom(pump_id, impeller_id, seal_id, bearing_id, motor_id)
        
        self.occlusion_renderer.create_component_object(
            component_id=pump_id,
            world_position=np.array([0.0, 0.0, 2.0]),
            component_type="pump",
            size=0.6,
            color=(0, 100, 255)
        )
        
        self.occlusion_renderer.create_component_object(
            component_id=bearing_id,
            world_position=np.array([0.2, 0.0, 2.0]),
            component_type="bearing",
            size=0.3,
            color=(150, 150, 150)
        )
        
        self.occlusion_renderer.create_component_object(
            component_id=impeller_id,
            world_position=np.array([0.0, 0.1, 2.0]),
            component_type="gear",
            size=0.25,
            color=(200, 100, 50)
        )
        
        self.occlusion_renderer.create_component_object(
            component_id=motor_id,
            world_position=np.array([0.3, 0.0, 2.0]),
            component_type="motor",
            size=0.4,
            color=(255, 100, 0)
        )
        
        self.state.knowledge_graph_loaded = True
        self.state.bom_loaded = True
        self.state.current_equipment_id = pump_id
        self.state.equipment_identified = True
        
        self.path_generator = MaintenancePathGenerator(self.knowledge_graph, self.bom_database)
        
        print(f"[初始化] 已加载示例设备: {pump_equipment.name}")
        print(f"[初始化] 包含 {len(self.knowledge_graph._entities)} 个实体")
        
        return pump_id
        
    def _initialize_sample_bom(
        self,
        pump_id: str,
        impeller_id: str,
        seal_id: str,
        bearing_id: str,
        motor_id: str
    ):
        pump_entry = BOMEntry(
            part_number="PUMP-001",
            part_name="离心泵总成",
            quantity=1,
            level=0,
            disassembly_sequence=0,
            assembly_sequence=0,
            estimated_lifetime_hours=40000,
            mtbf_hours=10000,
            tools_required=["wrench"]
        )
        self.bom_database.add_part(pump_entry)
        
        impeller_entry = BOMEntry(
            part_number="IMP-001",
            part_name="叶轮",
            quantity=1,
            parent_part_number="PUMP-001",
            level=1,
            disassembly_sequence=2,
            assembly_sequence=3,
            estimated_lifetime_hours=20000,
            mtbf_hours=5000,
            tools_required=["wrench", "puller"],
            replacement_parts=["IMP-002", "IMP-003"]
        )
        self.bom_database.add_part(impeller_entry)
        
        seal_entry = BOMEntry(
            part_number="SEAL-001",
            part_name="机械密封",
            quantity=2,
            parent_part_number="PUMP-001",
            level=1,
            disassembly_sequence=1,
            assembly_sequence=4,
            estimated_lifetime_hours=8000,
            mtbf_hours=4000,
            tools_required=["wrench", "seal_tool"]
        )
        self.bom_database.add_part(seal_entry)
        
        bearing_entry = BOMEntry(
            part_number="BEAR-001",
            part_name="轴承组",
            quantity=2,
            parent_part_number="PUMP-001",
            level=1,
            disassembly_sequence=3,
            assembly_sequence=2,
            estimated_lifetime_hours=15000,
            mtbf_hours=7500,
            tools_required=["wrench", "puller", "heater"],
            replacement_parts=["BEAR-6205", "BEAR-6206"]
        )
        self.bom_database.add_part(bearing_entry)
        
        motor_entry = BOMEntry(
            part_number="MOTOR-7.5KW",
            part_name="驱动电机",
            quantity=1,
            parent_part_number="PUMP-001",
            level=1,
            disassembly_sequence=4,
            assembly_sequence=1,
            estimated_lifetime_hours=30000,
            mtbf_hours=20000,
            tools_required=["wrench", "screwdriver"]
        )
        self.bom_database.add_part(motor_entry)
        
    def set_mode(self, mode: str):
        if mode in [
            MaintenanceMode.VISUALIZATION,
            MaintenanceMode.DIAGNOSIS,
            MaintenanceMode.MAINTENANCE_GUIDE,
            MaintenanceMode.SLAM_MAPPING
        ]:
            self.state.current_mode = mode
            print(f"[系统] 切换到: {self.MODE_NAMES.get(mode, mode)}")
            
    def next_mode(self):
        modes = [
            MaintenanceMode.VISUALIZATION,
            MaintenanceMode.DIAGNOSIS,
            MaintenanceMode.MAINTENANCE_GUIDE,
            MaintenanceMode.SLAM_MAPPING
        ]
        current_idx = modes.index(self.state.current_mode)
        next_idx = (current_idx + 1) % len(modes)
        self.set_mode(modes[next_idx])
        
    def process_frame(
        self,
        frame: np.ndarray,
        vibration_data: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._update_fps()
        
        display_frame = frame.copy()
        diagnostics_info = {}
        
        if self.state.current_mode == MaintenanceMode.SLAM_MAPPING:
            display_frame = self._process_slam_mode(display_frame, diagnostics_info)
            
        elif self.state.current_mode == MaintenanceMode.VISUALIZATION:
            display_frame = self._process_visualization_mode(display_frame, diagnostics_info)
            
        elif self.state.current_mode == MaintenanceMode.DIAGNOSIS:
            display_frame = self._process_diagnosis_mode(display_frame, vibration_data, diagnostics_info)
            
        elif self.state.current_mode == MaintenanceMode.MAINTENANCE_GUIDE:
            display_frame = self._process_maintenance_mode(display_frame, diagnostics_info)
            
        display_frame = self._draw_system_info(display_frame, diagnostics_info)
        
        return display_frame, diagnostics_info
        
    def _process_slam_mode(
        self,
        frame: np.ndarray,
        info: Dict[str, Any]
    ) -> np.ndarray:
        result = frame.copy()
        
        timestamp = time.time()
        slam_result = self.slam.process_frame(frame, timestamp)
        
        features_vis = self.feature_extractor.draw_keypoints(frame, slam_result.keypoints)
        
        if self.slam.is_tracking():
            self.state.slam_tracking = True
            self.state.slam_initialized = True
            
            current_pose = self.slam.current_pose
            t = current_pose.translation
            
            info['SLAM状态'] = '追踪中'
            info['位置'] = f"X: {t[0]:.2f} Y: {t[1]:.2f} Z: {t[2]:.2f}"
            info['地图点'] = f"{len(self.slam.map.map_points)}"
            info['关键帧'] = f"{len(self.slam.map.keyframes)}"
            
            self.occlusion_renderer.update_objects_from_slam_map()
            
            result = self.occlusion_renderer.render(result, current_pose)
            
        else:
            self.state.slam_tracking = False
            info['SLAM状态'] = '初始化中/丢失'
            
        return result
        
    def _process_visualization_mode(
        self,
        frame: np.ndarray,
        info: Dict[str, Any]
    ) -> np.ndarray:
        result = frame.copy()
        
        flow_vectors, flow_vis = self.optical_flow.process_frame(frame, use_dense=False)
        
        h, w = frame.shape[:2]
        if self.state.equipment_identified:
            if self.slam.is_tracking():
                current_pose = self.slam.current_pose
                result = self.occlusion_renderer.render(result, current_pose)
            else:
                for obj_id, obj in self.occlusion_renderer._virtual_objects.items():
                    screen_x = int((obj.world_position[0] + 0.5) * w)
                    screen_y = int((0.5 - obj.world_position[1]) * h)
                    
                    box_size = int(obj.scale * 100)
                    
                    cv2.rectangle(
                        result,
                        (screen_x - box_size // 2, screen_y - box_size // 2),
                        (screen_x + box_size // 2, screen_y + box_size // 2),
                        obj.color,
                        2
                    )
                    
                    cv2.putText(
                        result,
                        obj.object_id,
                        (screen_x - 30, screen_y - box_size // 2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        obj.color,
                        1
                    )
                    
        if flow_vectors:
            flow_stats = self.optical_flow.get_flow_statistics()
            info['光流向量'] = f"{flow_stats.get('vector_count', 0)}"
            info['平均速度'] = f"{flow_stats.get('avg_magnitude', 0):.2f}"
            
        info['设备状态'] = '已识别' if self.state.equipment_identified else '未识别'
        
        return result
        
    def _process_diagnosis_mode(
        self,
        frame: np.ndarray,
        vibration_data: Optional[Dict[str, Any]],
        info: Dict[str, Any]
    ) -> np.ndarray:
        result = frame.copy()
        
        result, fault_summary = self.fault_visualizer.process_frame(
            frame,
            vibration_data=vibration_data
        )
        
        if fault_summary.get('overall_severity', 0) > 0:
            self.state.fault_detected = True
            info['故障状态'] = fault_summary.get('status_text', '正常')
            info['严重故障'] = f"{fault_summary.get('critical_count', 0)}"
            info['警告'] = f"{fault_summary.get('warning_count', 0)}"
            
            if fault_summary.get('fault_regions'):
                for i, region in enumerate(fault_summary['fault_regions'][:3]):
                    info[f"故障{i+1}"] = f"{region['type']} (置信度:{region['confidence']:.0%})"
                    
        else:
            self.state.fault_detected = False
            info['故障状态'] = '正常'
            
        heatmap, thermal_overlay, thermal_stats = self.thermal_analyzer.analyze_frame(frame)
        
        info['平均温度'] = f"{thermal_stats.get('avg_temperature', 25):.1f}°C"
        info['最高温度'] = f"{thermal_stats.get('max_temperature', 25):.1f}°C"
        
        hot_regions = self.thermal_analyzer.find_hot_regions(frame)
        if hot_regions:
            info['热点区域'] = f"{len(hot_regions)} 个"
            
        return result
        
    def _process_maintenance_mode(
        self,
        frame: np.ndarray,
        info: Dict[str, Any]
    ) -> np.ndarray:
        result = frame.copy()
        
        if not self.state.maintenance_path_generated:
            if self.state.fault_detected and self.path_generator:
                faults = self.knowledge_graph.get_entities_by_type(EntityType.FAULT)
                
                if faults:
                    target_fault = faults[0]
                    
                    path = self.path_generator.generate_fault_repair_path(
                        target_fault.entity_id,
                        self.state.current_equipment_id
                    )
                    
                    if path:
                        self.current_maintenance_path = path
                        self.state.maintenance_path_generated = True
                        self.state.current_maintenance_step = 0
                        print(f"[维修指引] 已生成维修路径，共 {len(path.steps)} 步")
                        
            elif self.state.equipment_identified and self.path_generator:
                path = self.path_generator.generate_inspection_path(
                    self.state.current_equipment_id
                )
                
                if path:
                    self.current_maintenance_path = path
                    self.state.maintenance_path_generated = True
                    self.state.current_maintenance_step = 0
                    
        if self.current_maintenance_path and self.state.maintenance_path_generated:
            path = self.current_maintenance_path
            
            h, w = frame.shape[:2]
            
            panel_y = h - 150
            panel_h = 140
            
            cv2.rectangle(
                result,
                (10, panel_y),
                (w - 10, h - 10),
                (0, 0, 0),
                -1
            )
            cv2.rectangle(
                result,
                (10, panel_y),
                (w - 10, h - 10),
                (0, 150, 255),
                2
            )
            
            title = f"维修指引 - 步骤 {self.state.current_maintenance_step + 1}/{len(path.steps)}"
            cv2.putText(
                result,
                title,
                (20, panel_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 150, 255),
                2
            )
            
            current_step_idx = self.state.current_maintenance_step
            if 0 <= current_step_idx < len(path.steps):
                step = path.steps[current_step_idx]
                
                step_desc = f"[{step.task_type.upper()}] {step.name}"
                cv2.putText(
                    result,
                    step_desc,
                    (20, panel_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )
                
                if step.description:
                    cv2.putText(
                        result,
                        step.description,
                        (20, panel_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (200, 200, 200),
                        1
                    )
                    
                if step.required_tools:
                    tools_text = f"所需工具: {', '.join(step.required_tools)}"
                    cv2.putText(
                        result,
                        tools_text,
                        (20, panel_y + 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 255),
                        1
                    )
                    
            progress_info = f"预计总时间: {path.estimated_total_time:.0f}分钟 | 难度: {'★' * int(path.difficulty_rating)}"
            cv2.putText(
                result,
                progress_info,
                (20, panel_y + 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 150, 150),
                1
            )
            
            info['维修步骤'] = f"{self.state.current_maintenance_step + 1}/{len(path.steps)}"
            info['总时间'] = f"{path.estimated_total_time:.0f}分钟"
            
        else:
            h, w = frame.shape[:2]
            cv2.putText(
                result,
                "等待故障检测...",
                (20, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )
            info['维修状态'] = '等待中'
            
        return result
        
    def _draw_system_info(
        self,
        frame: np.ndarray,
        info: Dict[str, Any]
    ) -> np.ndarray:
        result = frame.copy()
        h, w = result.shape[:2]
        
        panel_w = 250
        panel_h = 100 + len(info) * 20
        
        cv2.rectangle(
            result,
            (w - panel_w - 10, 10),
            (w - 10, panel_h),
            (0, 0, 0),
            -1
        )
        cv2.rectangle(
            result,
            (w - panel_w - 10, 10),
            (w - 10, panel_h),
            (0, 150, 255),
            1
        )
        
        mode_name = self.MODE_NAMES.get(self.state.current_mode, self.state.current_mode)
        cv2.putText(
            result,
            f"[模式] {mode_name}",
            (w - panel_w, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )
        
        cv2.putText(
            result,
            f"FPS: {self._fps}",
            (w - panel_w, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        y_offset = 70
        for key, value in info.items():
            if y_offset + 15 < panel_h:
                text = f"{key}: {value}"
                cv2.putText(
                    result,
                    text,
                    (w - panel_w, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (200, 200, 200),
                    1
                )
                y_offset += 15
                
        help_text = "按 'm' 切换模式 | 'n' 下一步 | 'q' 退出"
        cv2.putText(
            result,
            help_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1
        )
        
        return result
        
    def next_maintenance_step(self) -> bool:
        if not self.current_maintenance_path:
            return False
            
        total_steps = len(self.current_maintenance_path.steps)
        
        if self.state.current_maintenance_step < total_steps - 1:
            self.state.current_maintenance_step += 1
            print(f"[维修指引] 进入步骤 {self.state.current_maintenance_step + 1}")
            return True
        else:
            print("[维修指引] 已完成所有步骤！")
            return False
            
    def reset(self):
        self.slam.reset()
        self.optical_flow.reset()
        self.thermal_analyzer.reset()
        self.fault_visualizer.reset()
        
        self.state = SystemState()
        self.current_maintenance_path = None
        
    def get_system_stats(self) -> Dict[str, Any]:
        return {
            'mode': self.state.current_mode,
            'slam_tracking': self.state.slam_tracking,
            'equipment_identified': self.state.equipment_identified,
            'fault_detected': self.state.fault_detected,
            'maintenance_active': self.state.maintenance_path_generated,
            'knowledge_graph_entities': len(self.knowledge_graph._entities),
            'slam_map_points': len(self.slam.map.map_points) if self.slam and self.slam.map else 0
        }
