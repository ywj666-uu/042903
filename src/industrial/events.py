import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from enum import Enum, auto
import numpy as np


class IndustrialEventType(Enum):
    VIBRATION_CAPTURED = auto()
    VIBRATION_ANALYZED = auto()
    FAULT_DETECTED = auto()
    FAULT_CLEARED = auto()
    
    AR_MARKER_DETECTED = auto()
    AR_OVERLAY_UPDATED = auto()
    DISASSEMBLY_STEP_COMPLETED = auto()
    
    PART_RECOGNIZED = auto()
    PART_NOT_RECOGNIZED = auto()
    INVENTORY_ALERT = auto()
    INVENTORY_RESTOCKED = auto()
    
    GESTURE_CAPTURED = auto()
    GESTURE_MATCHED = auto()
    REMOTE_INSTRUCTION_SENT = auto()
    REMOTE_INSTRUCTION_RECEIVED = auto()
    
    ENERGY_DATA_UPDATED = auto()
    HEATMAP_UPDATED = auto()
    OPTIMIZATION_RECOMMENDED = auto()
    PEAK_WARNING = auto()
    
    EQUIPMENT_STATUS_UPDATED = auto()
    MAINTENANCE_ALERT = auto()
    TASK_ASSIGNED = auto()
    TASK_COMPLETED = auto()


class FaultSeverity(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class EquipmentStatus(Enum):
    ONLINE = auto()
    OFFLINE = auto()
    MAINTENANCE = auto()
    WARNING = auto()
    ERROR = auto()


class PartType(Enum):
    BEARING = "轴承"
    GEAR = "齿轮"
    MOTOR = "电机"
    PUMP = "泵"
    VALVE = "阀门"
    SENSOR = "传感器"
    CABLE = "电缆"
    OTHER = "其他"


@dataclass
class VibrationData:
    timestamp: float = field(default_factory=time.time)
    equipment_id: str = ""
    raw_data: np.ndarray = field(default_factory=lambda: np.array([]))
    sampling_rate: int = 44100
    duration: float = 1.0
    
    frequency_domain: Optional[np.ndarray] = None
    dominant_frequencies: List[float] = field(default_factory=list)
    rms_value: float = 0.0
    peak_value: float = 0.0
    crest_factor: float = 0.0
    kurtosis: float = 0.0


@dataclass
class FaultInfo:
    equipment_id: str = ""
    fault_type: str = ""
    severity: FaultSeverity = FaultSeverity.LOW
    confidence: float = 0.0
    detected_at: float = field(default_factory=time.time)
    location: str = ""
    description: str = ""
    recommended_action: str = ""
    historical_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'equipment_id': self.equipment_id,
            'fault_type': self.fault_type,
            'severity': self.severity.name,
            'severity_value': self.severity.value,
            'confidence': self.confidence,
            'detected_at': self.detected_at,
            'location': self.location,
            'description': self.description,
            'recommended_action': self.recommended_action
        }


@dataclass
class ARMarker:
    marker_id: int = 0
    equipment_id: str = ""
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 0.0
    detected_at: float = field(default_factory=time.time)


@dataclass
class DisassemblyStep:
    step_id: int = 0
    description: str = ""
    equipment_id: str = ""
    part_name: str = ""
    expected_time: float = 0.0
    is_completed: bool = False
    completed_at: Optional[float] = None
    difficulty: int = 1
    tools: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    tips: List[str] = field(default_factory=list)
    next_steps: List[int] = field(default_factory=list)


@dataclass
class PartInfo:
    part_id: str = ""
    part_type: PartType = PartType.OTHER
    model_number: str = ""
    serial_number: str = ""
    description: str = ""
    specifications: Dict[str, Any] = field(default_factory=dict)
    
    recognized_at: float = field(default_factory=time.time)
    confidence: float = 0.0
    recognition_method: str = ""  # "qrcode", "fluorescent", "visual"
    
    image_features: Dict[str, Any] = field(default_factory=dict)
    qr_data: str = ""
    fluorescent_markers: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class InventoryItem:
    part_id: str = ""
    quantity: int = 0
    min_threshold: int = 10
    max_threshold: int = 100
    location: str = ""
    last_restocked: float = 0.0
    last_used: float = 0.0
    
    unit_cost: float = 0.0
    supplier: str = ""
    lead_time_days: int = 7
    
    is_alert_active: bool = False
    alert_level: int = 0
    
    usage_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class GestureTemplate:
    gesture_id: str = ""
    name: str = ""
    description: str = ""
    equipment_id: str = ""
    task_id: str = ""
    
    landmarks_sequence: List[Dict[str, Any]] = field(default_factory=list)
    hand_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    finger_angles: List[Dict[str, float]] = field(default_factory=list)
    
    duration: float = 0.0
    author_id: str = ""
    difficulty: int = 1
    created_at: float = field(default_factory=time.time)
    
    instructions: List[str] = field(default_factory=list)
    safety_notes: List[str] = field(default_factory=list)


@dataclass
class EnergyData:
    timestamp: float = field(default_factory=time.time)
    equipment_id: str = ""
    location: str = ""
    
    current_a: float = 0.0
    voltage_v: float = 0.0
    power_kw: float = 0.0
    energy_kwh: float = 0.0
    power_factor: float = 1.0
    
    temperature_c: float = 25.0
    humidity_rh: float = 50.0
    vibration_level: float = 0.0
    
    status: EquipmentStatus = EquipmentStatus.ONLINE
    is_peak_hour: bool = False
    
    aggregated: bool = False
    aggregation_period: str = ""


@dataclass
class HeatmapCell:
    row: int = 0
    col: int = 0
    x: float = 0.0
    y: float = 0.0
    width: float = 0.1
    height: float = 0.1
    
    power_density: float = 0.0
    temperature: float = 25.0
    equipment_count: int = 0
    equipment_ids: List[str] = field(default_factory=list)
    
    color: Tuple[int, int, int] = (0, 0, 255)
    intensity: float = 0.0


@dataclass
class OptimizationRecommendation:
    recommendation_id: str = ""
    timestamp: float = field(default_factory=time.time)
    priority: int = 1
    
    type: str = ""  # "load_shift", "equipment_adjustment", "maintenance_schedule"
    title: str = ""
    description: str = ""
    
    estimated_savings_kwh: float = 0.0
    estimated_savings_rmb: float = 0.0
    implementation_cost: float = 0.0
    
    affected_equipment: List[str] = field(default_factory=list)
    suggested_time: str = ""
    required_actions: List[str] = field(default_factory=list)
    
    is_implemented: bool = False
    implemented_at: Optional[float] = None
    actual_savings: Optional[float] = None


@dataclass
class EquipmentInfo:
    equipment_id: str = ""
    name: str = ""
    location: str = ""
    type: str = ""
    model: str = ""
    serial_number: str = ""
    
    installation_date: float = 0.0
    last_maintenance: float = 0.0
    next_scheduled_maintenance: float = 0.0
    
    status: EquipmentStatus = EquipmentStatus.ONLINE
    health_score: float = 100.0
    
    operating_hours: float = 0.0
    total_running_hours: float = 0.0
    
    specifications: Dict[str, Any] = field(default_factory=dict)
    maintenance_history: List[Dict[str, Any]] = field(default_factory=list)
    fault_history: List[FaultInfo] = field(default_factory=list)
    
    realtime_data: Dict[str, Any] = field(default_factory=dict)
    linked_parts: List[str] = field(default_factory=list)
    
    position_3d: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_3d: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_3d: Tuple[float, float, float] = (1.0, 1.0, 1.0)
