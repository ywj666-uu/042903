import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from enum import Enum, auto
import uuid


class EntityType(Enum):
    EQUIPMENT = auto()
    COMPONENT = auto()
    PART = auto()
    TOOL = auto()
    MAINTENANCE_TASK = auto()
    FAULT = auto()
    SYMPTOM = auto()
    MATERIAL = auto()
    SAFETY_PRECAUTION = auto()


class RelationType(Enum):
    CONTAINS = auto()
    IS_PART_OF = auto()
    CONNECTED_TO = auto()
    REQUIRES_TOOL = auto()
    REQUIRES_PART = auto()
    REQUIRES_MATERIAL = auto()
    HAS_FAULT = auto()
    EXHIBITS_SYMPTOM = auto()
    CAUSED_BY = auto()
    REQUIRES_MAINTENANCE = auto()
    PRECEDES = auto()
    FOLLOWS = auto()
    USES_METHOD = auto()
    HAS_SAFETY_PRECAUTION = auto()


@dataclass
class Entity:
    entity_id: str = ""
    entity_type: EntityType = EntityType.COMPONENT
    
    name: str = ""
    description: str = ""
    display_name: str = ""
    
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.entity_id:
            self.entity_id = self._generate_id()
        if not self.display_name:
            self.display_name = self.name
            
    def _generate_id(self) -> str:
        prefix = {
            EntityType.EQUIPMENT: "EQ",
            EntityType.COMPONENT: "CP",
            EntityType.PART: "PT",
            EntityType.TOOL: "TL",
            EntityType.MAINTENANCE_TASK: "MT",
            EntityType.FAULT: "FT",
            EntityType.SYMPTOM: "SM",
            EntityType.MATERIAL: "MTL",
            EntityType.SAFETY_PRECAUTION: "SP"
        }.get(self.entity_type, "EN")
        
        return f"{prefix}_{uuid.uuid4().hex[:8]}"
        
    def get_attribute(self, key: str, default: Any = None) -> Any:
        return self.attributes.get(key, default)
        
    def set_attribute(self, key: str, value: Any):
        self.attributes[key] = value
        self.updated_at = time.time()
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'entity_id': self.entity_id,
            'entity_type': self.entity_type.name,
            'name': self.name,
            'description': self.description,
            'display_name': self.display_name,
            'attributes': self.attributes,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'metadata': self.metadata
        }
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Entity':
        entity_type = EntityType[data.get('entity_type', 'COMPONENT')]
        return cls(
            entity_id=data.get('entity_id', ''),
            entity_type=entity_type,
            name=data.get('name', ''),
            description=data.get('description', ''),
            display_name=data.get('display_name', ''),
            attributes=data.get('attributes', {}),
            created_at=data.get('created_at', time.time()),
            updated_at=data.get('updated_at', time.time()),
            metadata=data.get('metadata', {})
        )


@dataclass
class Equipment(Entity):
    model_number: str = ""
    serial_number: str = ""
    manufacturer: str = ""
    
    installation_date: float = 0.0
    last_maintenance_date: float = 0.0
    
    rated_power_kw: float = 0.0
    operating_hours: float = 0.0
    
    components: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        super().__post_init__()
        self.entity_type = EntityType.EQUIPMENT
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'model_number': self.model_number,
            'serial_number': self.serial_number,
            'manufacturer': self.manufacturer,
            'installation_date': self.installation_date,
            'last_maintenance_date': self.last_maintenance_date,
            'rated_power_kw': self.rated_power_kw,
            'operating_hours': self.operating_hours,
            'components': self.components
        })
        return base


@dataclass
class Component(Entity):
    equipment_id: str = ""
    parent_component_id: Optional[str] = None
    
    part_number: str = ""
    quantity: int = 1
    
    position_3d: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_3d: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    
    child_components: List[str] = field(default_factory=list)
    
    disassembly_order: int = 0
    assembly_order: int = 0
    
    difficulty_level: int = 1
    
    def __post_init__(self):
        super().__post_init__()
        self.entity_type = EntityType.COMPONENT
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'equipment_id': self.equipment_id,
            'parent_component_id': self.parent_component_id,
            'part_number': self.part_number,
            'quantity': self.quantity,
            'position_3d': self.position_3d,
            'size_3d': self.size_3d,
            'child_components': self.child_components,
            'disassembly_order': self.disassembly_order,
            'assembly_order': self.assembly_order,
            'difficulty_level': self.difficulty_level
        })
        return base


@dataclass
class Part(Entity):
    part_number: str = ""
    manufacturer_part_number: str = ""
    
    unit_cost: float = 0.0
    supplier: str = ""
    
    specifications: Dict[str, Any] = field(default_factory=dict)
    
    compatible_with: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        super().__post_init__()
        self.entity_type = EntityType.PART
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'part_number': self.part_number,
            'manufacturer_part_number': self.manufacturer_part_number,
            'unit_cost': self.unit_cost,
            'supplier': self.supplier,
            'specifications': self.specifications,
            'compatible_with': self.compatible_with
        })
        return base


@dataclass
class Tool(Entity):
    tool_type: str = ""
    size: str = ""
    
    recommended_for: List[str] = field(default_factory=list)
    
    safety_instructions: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        super().__post_init__()
        self.entity_type = EntityType.TOOL
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'tool_type': self.tool_type,
            'size': self.size,
            'recommended_for': self.recommended_for,
            'safety_instructions': self.safety_instructions
        })
        return base


@dataclass
class Fault(Entity):
    fault_code: str = ""
    severity: int = 1
    
    typical_symptoms: List[str] = field(default_factory=list)
    possible_causes: List[str] = field(default_factory=list)
    
    affected_components: List[str] = field(default_factory=list)
    
    recommended_actions: List[str] = field(default_factory=list)
    estimated_repair_time: float = 0.0
    
    def __post_init__(self):
        super().__post_init__()
        self.entity_type = EntityType.FAULT
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'fault_code': self.fault_code,
            'severity': self.severity,
            'typical_symptoms': self.typical_symptoms,
            'possible_causes': self.possible_causes,
            'affected_components': self.affected_components,
            'recommended_actions': self.recommended_actions,
            'estimated_repair_time': self.estimated_repair_time
        })
        return base


@dataclass
class MaintenanceTask(Entity):
    task_type: str = ""
    
    target_component: Optional[str] = None
    
    required_tools: List[str] = field(default_factory=list)
    required_parts: List[str] = field(default_factory=list)
    required_materials: List[str] = field(default_factory=list)
    
    steps: List[Dict[str, Any]] = field(default_factory=list)
    
    estimated_duration: float = 0.0
    difficulty_rating: int = 1
    
    safety_precautions: List[str] = field(default_factory=list)
    
    prerequisites: List[str] = field(default_factory=list)
    dependent_tasks: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        super().__post_init__()
        self.entity_type = EntityType.MAINTENANCE_TASK
        
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            'task_type': self.task_type,
            'target_component': self.target_component,
            'required_tools': self.required_tools,
            'required_parts': self.required_parts,
            'required_materials': self.required_materials,
            'steps': self.steps,
            'estimated_duration': self.estimated_duration,
            'difficulty_rating': self.difficulty_rating,
            'safety_precautions': self.safety_precautions,
            'prerequisites': self.prerequisites,
            'dependent_tasks': self.dependent_tasks
        })
        return base


@dataclass
class Relation:
    relation_id: str = ""
    relation_type: RelationType = RelationType.CONTAINS
    
    source_entity_id: str = ""
    target_entity_id: str = ""
    
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    weight: float = 1.0
    
    created_at: float = field(default_factory=time.time)
    
    def __post_init__(self):
        if not self.relation_id:
            self.relation_id = f"RL_{uuid.uuid4().hex[:8]}"
            
    def to_dict(self) -> Dict[str, Any]:
        return {
            'relation_id': self.relation_id,
            'relation_type': self.relation_type.name,
            'source_entity_id': self.source_entity_id,
            'target_entity_id': self.target_entity_id,
            'attributes': self.attributes,
            'weight': self.weight,
            'created_at': self.created_at
        }
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Relation':
        relation_type = RelationType[data.get('relation_type', 'CONTAINS')]
        return cls(
            relation_id=data.get('relation_id', ''),
            relation_type=relation_type,
            source_entity_id=data.get('source_entity_id', ''),
            target_entity_id=data.get('target_entity_id', ''),
            attributes=data.get('attributes', {}),
            weight=data.get('weight', 1.0),
            created_at=data.get('created_at', time.time())
        )
