import time
from typing import Dict, Any, Optional, List, Tuple, Set
from dataclasses import dataclass, field
from collections import deque, defaultdict
import json

from .entities import (
    Entity,
    EntityType,
    Relation,
    RelationType,
    Equipment,
    Component,
    Part,
    Tool,
    Fault,
    MaintenanceTask
)


@dataclass
class BOMEntry:
    part_number: str = ""
    part_name: str = ""
    quantity: int = 1
    
    parent_part_number: Optional[str] = None
    
    level: int = 0
    
    specifications: Dict[str, Any] = field(default_factory=dict)
    
    replacement_parts: List[str] = field(default_factory=list)
    
    disassembly_sequence: int = 0
    assembly_sequence: int = 0
    
    estimated_lifetime_hours: float = 0.0
    mtbf_hours: float = 0.0
    
    tools_required: List[str] = field(default_factory=list)


@dataclass
class MaintenancePath:
    path_id: str = ""
    
    steps: List[MaintenanceTask] = field(default_factory=list)
    
    estimated_total_time: float = 0.0
    difficulty_rating: float = 1.0
    
    required_tools: Set[str] = field(default_factory=set)
    required_parts: Set[str] = field(default_factory=set)
    
    safety_precautions: List[str] = field(default_factory=list)
    
    prerequisites: List[str] = field(default_factory=list)
    
    confidence_score: float = 0.0


class BOMDatabase:
    def __init__(self):
        self._parts: Dict[str, BOMEntry] = {}
        self._hierarchy: Dict[str, List[str]] = {}
        self._parent_map: Dict[str, str] = {}
        
    def add_part(self, entry: BOMEntry) -> bool:
        self._parts[entry.part_number] = entry
        
        if entry.parent_part_number:
            if entry.parent_part_number not in self._hierarchy:
                self._hierarchy[entry.parent_part_number] = []
            self._hierarchy[entry.parent_part_number].append(entry.part_number)
            self._parent_map[entry.part_number] = entry.parent_part_number
            
        return True
        
    def get_part(self, part_number: str) -> Optional[BOMEntry]:
        return self._parts.get(part_number)
        
    def get_children(self, parent_part_number: str) -> List[BOMEntry]:
        children = []
        for part_num in self._hierarchy.get(parent_part_number, []):
            part = self._parts.get(part_num)
            if part:
                children.append(part)
        return children
        
    def get_parent(self, part_number: str) -> Optional[BOMEntry]:
        parent_num = self._parent_map.get(part_number)
        if parent_num:
            return self._parts.get(parent_num)
        return None
        
    def get_all_children_recursive(self, parent_part_number: str) -> List[BOMEntry]:
        all_children = []
        stack = [parent_part_number]
        
        while stack:
            current = stack.pop()
            children = self.get_children(current)
            
            for child in children:
                all_children.append(child)
                stack.append(child.part_number)
                
        return all_children
        
    def get_disassembly_order(self, parent_part_number: str) -> List[BOMEntry]:
        children = self.get_all_children_recursive(parent_part_number)
        return sorted(children, key=lambda p: p.disassembly_sequence)
        
    def get_assembly_order(self, parent_part_number: str) -> List[BOMEntry]:
        children = self.get_all_children_recursive(parent_part_number)
        return sorted(children, key=lambda p: p.assembly_sequence)
        
    def get_root_parts(self) -> List[BOMEntry]:
        roots = []
        for part_num, entry in self._parts.items():
            if entry.parent_part_number is None or entry.level == 0:
                roots.append(entry)
        return roots
        
    def search_parts(self, query: str) -> List[BOMEntry]:
        results = []
        query_lower = query.lower()
        
        for part_num, entry in self._parts.items():
            if (query_lower in part_num.lower() or
                query_lower in entry.part_name.lower() or
                any(query_lower in rp.lower() for rp in entry.replacement_parts)):
                results.append(entry)
                
        return results
        
    def get_tools_for_part(self, part_number: str) -> List[str]:
        part = self._parts.get(part_number)
        if part:
            return part.tools_required.copy()
        return []
        
    def load_from_json(self, json_path: str) -> bool:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            for entry_data in data.get('parts', []):
                entry = BOMEntry(
                    part_number=entry_data.get('part_number', ''),
                    part_name=entry_data.get('part_name', ''),
                    quantity=entry_data.get('quantity', 1),
                    parent_part_number=entry_data.get('parent_part_number'),
                    level=entry_data.get('level', 0),
                    specifications=entry_data.get('specifications', {}),
                    replacement_parts=entry_data.get('replacement_parts', []),
                    disassembly_sequence=entry_data.get('disassembly_sequence', 0),
                    assembly_sequence=entry_data.get('assembly_sequence', 0),
                    estimated_lifetime_hours=entry_data.get('estimated_lifetime_hours', 0.0),
                    mtbf_hours=entry_data.get('mtbf_hours', 0.0),
                    tools_required=entry_data.get('tools_required', [])
                )
                self.add_part(entry)
                
            return True
        except Exception as e:
            print(f"加载BOM数据库失败: {e}")
            return False
            
    def save_to_json(self, json_path: str) -> bool:
        try:
            data = {
                'parts': [
                    {
                        'part_number': p.part_number,
                        'part_name': p.part_name,
                        'quantity': p.quantity,
                        'parent_part_number': p.parent_part_number,
                        'level': p.level,
                        'specifications': p.specifications,
                        'replacement_parts': p.replacement_parts,
                        'disassembly_sequence': p.disassembly_sequence,
                        'assembly_sequence': p.assembly_sequence,
                        'estimated_lifetime_hours': p.estimated_lifetime_hours,
                        'mtbf_hours': p.mtbf_hours,
                        'tools_required': p.tools_required
                    }
                    for p in self._parts.values()
                ]
            }
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
            return True
        except Exception as e:
            print(f"保存BOM数据库失败: {e}")
            return False


class KnowledgeGraph:
    def __init__(self):
        self._entities: Dict[str, Entity] = {}
        self._relations: Dict[str, Relation] = {}
        
        self._outgoing_relations: Dict[str, List[str]] = defaultdict(list)
        self._incoming_relations: Dict[str, List[str]] = defaultdict(list)
        
        self._entity_index: Dict[EntityType, List[str]] = defaultdict(list)
        
        self._relation_index: Dict[RelationType, List[str]] = defaultdict(list)
        
    def add_entity(self, entity: Entity) -> str:
        if entity.entity_id in self._entities:
            return entity.entity_id
            
        self._entities[entity.entity_id] = entity
        self._entity_index[entity.entity_type].append(entity.entity_id)
        
        return entity.entity_id
        
    def get_entity(self, entity_id: str) -> Optional[Entity]:
        return self._entities.get(entity_id)
        
    def add_relation(self, relation: Relation) -> str:
        if relation.relation_id in self._relations:
            return relation.relation_id
            
        if relation.source_entity_id not in self._entities:
            print(f"警告: 源实体不存在: {relation.source_entity_id}")
            return ""
            
        if relation.target_entity_id not in self._entities:
            print(f"警告: 目标实体不存在: {relation.target_entity_id}")
            return ""
            
        self._relations[relation.relation_id] = relation
        
        self._outgoing_relations[relation.source_entity_id].append(relation.relation_id)
        self._incoming_relations[relation.target_entity_id].append(relation.relation_id)
        
        self._relation_index[relation.relation_type].append(relation.relation_id)
        
        return relation.relation_id
        
    def add_relation_by_type(
        self,
        source_entity_id: str,
        target_entity_id: str,
        relation_type: RelationType,
        attributes: Dict[str, Any] = None,
        weight: float = 1.0
    ) -> str:
        relation = Relation(
            relation_type=relation_type,
            source_entity_id=source_entity_id,
            target_entity_id=target_entity_id,
            attributes=attributes or {},
            weight=weight
        )
        return self.add_relation(relation)
        
    def get_outgoing_relations(
        self,
        entity_id: str,
        relation_type: Optional[RelationType] = None
    ) -> List[Tuple[Relation, Entity]]:
        results = []
        
        for rel_id in self._outgoing_relations.get(entity_id, []):
            relation = self._relations.get(rel_id)
            if not relation:
                continue
                
            if relation_type and relation.relation_type != relation_type:
                continue
                
            target_entity = self._entities.get(relation.target_entity_id)
            if target_entity:
                results.append((relation, target_entity))
                
        return results
        
    def get_incoming_relations(
        self,
        entity_id: str,
        relation_type: Optional[RelationType] = None
    ) -> List[Tuple[Relation, Entity]]:
        results = []
        
        for rel_id in self._incoming_relations.get(entity_id, []):
            relation = self._relations.get(rel_id)
            if not relation:
                continue
                
            if relation_type and relation.relation_type != relation_type:
                continue
                
            source_entity = self._entities.get(relation.source_entity_id)
            if source_entity:
                results.append((relation, source_entity))
                
        return results
        
    def get_entities_by_type(self, entity_type: EntityType) -> List[Entity]:
        entities = []
        for entity_id in self._entity_index.get(entity_type, []):
            entity = self._entities.get(entity_id)
            if entity:
                entities.append(entity)
        return entities
        
    def find_path(
        self,
        start_entity_id: str,
        end_entity_id: str,
        max_depth: int = 10
    ) -> List[Tuple[Relation, Entity]]:
        if start_entity_id == end_entity_id:
            return []
            
        visited = set()
        queue = deque([(start_entity_id, [])])
        
        while queue and len(queue) <= max_depth:
            current_id, path = queue.popleft()
            
            if current_id == end_entity_id:
                return path
                
            if current_id in visited:
                continue
            visited.add(current_id)
            
            for rel_id in self._outgoing_relations.get(current_id, []):
                relation = self._relations.get(rel_id)
                if not relation:
                    continue
                    
                target_entity = self._entities.get(relation.target_entity_id)
                if target_entity:
                    new_path = path + [(relation, target_entity)]
                    queue.append((relation.target_entity_id, new_path))
                    
        return []
        
    def find_shortest_path(
        self,
        start_entity_id: str,
        end_entity_id: str
    ) -> List[Tuple[Relation, Entity]]:
        return self.find_path(start_entity_id, end_entity_id)
        
    def get_connected_components(
        self,
        entity_id: str,
        relation_types: Optional[List[RelationType]] = None
    ) -> Set[str]:
        visited = set()
        queue = deque([entity_id])
        
        while queue:
            current_id = queue.popleft()
            
            if current_id in visited:
                continue
            visited.add(current_id)
            
            for rel_id in self._outgoing_relations.get(current_id, []):
                relation = self._relations.get(rel_id)
                if not relation:
                    continue
                    
                if relation_types and relation.relation_type not in relation_types:
                    continue
                    
                if relation.target_entity_id not in visited:
                    queue.append(relation.target_entity_id)
                    
            for rel_id in self._incoming_relations.get(current_id, []):
                relation = self._relations.get(rel_id)
                if not relation:
                    continue
                    
                if relation_types and relation.relation_type not in relation_types:
                    continue
                    
                if relation.source_entity_id not in visited:
                    queue.append(relation.source_entity_id)
                    
        return visited
        
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'total_entities': len(self._entities),
            'total_relations': len(self._relations),
            'entities_by_type': {
                et.name: len(self._entity_index.get(et, []))
                for et in EntityType
            },
            'relations_by_type': {
                rt.name: len(self._relation_index.get(rt, []))
                for rt in RelationType
            }
        }
        
    def clear(self):
        self._entities.clear()
        self._relations.clear()
        self._outgoing_relations.clear()
        self._incoming_relations.clear()
        self._entity_index.clear()
        self._relation_index.clear()


class MaintenancePathGenerator:
    def __init__(self, knowledge_graph: KnowledgeGraph, bom_database: BOMDatabase):
        self.kg = knowledge_graph
        self.bom = bom_database
        
    def generate_replacement_path(
        self,
        component_id: str,
        equipment_id: str
    ) -> Optional[MaintenancePath]:
        component = self.kg.get_entity(component_id)
        if not component:
            return None
            
        equipment = self.kg.get_entity(equipment_id)
        if not equipment:
            return None
            
        path = MaintenancePath()
        
        disassembly_tasks = self._generate_disassembly_tasks(component_id, equipment_id)
        replacement_task = self._generate_replacement_task(component_id)
        assembly_tasks = self._generate_assembly_tasks(component_id, equipment_id)
        
        path.steps = disassembly_tasks + [replacement_task] + assembly_tasks
        
        required_tools = set()
        required_parts = set()
        safety_precautions = set()
        
        for task in path.steps:
            required_tools.update(task.required_tools)
            required_parts.update(task.required_parts)
            safety_precautions.update(task.safety_precautions)
            
        path.required_tools = required_tools
        path.required_parts = required_parts
        path.safety_precautions = list(safety_precautions)
        
        path.estimated_total_time = sum(t.estimated_duration for t in path.steps)
        path.difficulty_rating = sum(t.difficulty_rating for t in path.steps) / len(path.steps)
        
        path.confidence_score = 0.85
        
        return path
        
    def _generate_disassembly_tasks(
        self,
        target_component_id: str,
        equipment_id: str
    ) -> List[MaintenanceTask]:
        tasks = []
        
        path_to_target = self.kg.find_path(equipment_id, target_component_id)
        
        component = self.kg.get_entity(target_component_id)
        if isinstance(component, Component):
            bom_entry = self.bom.get_part(component.part_number)
            if bom_entry:
                parent = self.bom.get_parent(component.part_number)
                
                while parent:
                    task = MaintenanceTask(
                        task_type="disassembly",
                        target_component=parent.part_number,
                        name=f"拆卸 {parent.part_name}",
                        description=f"为了访问目标部件，需要先拆卸 {parent.part_name}",
                        required_tools=self.bom.get_tools_for_part(parent.part_number),
                        estimated_duration=10.0,
                        difficulty_rating=parent.difficulty_level if hasattr(parent, 'difficulty_level') else 1
                    )
                    tasks.append(task)
                    
                    parent = self.bom.get_parent(parent.part_number)
                    
        return tasks
        
    def _generate_replacement_task(
        self,
        component_id: str
    ) -> MaintenanceTask:
        component = self.kg.get_entity(component_id)
        
        if isinstance(component, Component):
            bom_entry = self.bom.get_part(component.part_number)
            tools = self.bom.get_tools_for_part(component.part_number) if bom_entry else []
        else:
            tools = []
            
        return MaintenanceTask(
            task_type="replacement",
            target_component=component_id,
            name=f"更换 {component.name if component else '部件'}",
            description=f"移除旧部件并安装新部件",
            required_tools=tools,
            required_parts=[component_id] if component else [],
            estimated_duration=20.0,
            difficulty_rating=2
        )
        
    def _generate_assembly_tasks(
        self,
        target_component_id: str,
        equipment_id: str
    ) -> List[MaintenanceTask]:
        tasks = []
        
        component = self.kg.get_entity(target_component_id)
        if isinstance(component, Component):
            bom_entry = self.bom.get_part(component.part_number)
            if bom_entry:
                parent = self.bom.get_parent(component.part_number)
                
                while parent:
                    task = MaintenanceTask(
                        task_type="assembly",
                        target_component=parent.part_number,
                        name=f"安装 {parent.part_name}",
                        description=f"重新安装 {parent.part_name}",
                        required_tools=self.bom.get_tools_for_part(parent.part_number),
                        estimated_duration=10.0,
                        difficulty_rating=parent.difficulty_level if hasattr(parent, 'difficulty_level') else 1
                    )
                    tasks.append(task)
                    
                    parent = self.bom.get_parent(parent.part_number)
                    
        return tasks
        
    def generate_fault_repair_path(
        self,
        fault_id: str,
        equipment_id: str
    ) -> Optional[MaintenancePath]:
        fault = self.kg.get_entity(fault_id)
        if not fault or not isinstance(fault, Fault):
            return None
            
        affected_components = []
        for rel, entity in self.kg.get_outgoing_relations(fault_id, RelationType.HAS_FAULT):
            affected_components.append(entity.entity_id)
            
        if not affected_components:
            return None
            
        paths = []
        for comp_id in affected_components:
            path = self.generate_replacement_path(comp_id, equipment_id)
            if path:
                paths.append(path)
                
        if not paths:
            return None
            
        main_path = paths[0]
        
        for additional_path in paths[1:]:
            for task in additional_path.steps:
                if task.task_type == "replacement":
                    main_path.steps.append(task)
                    
        return main_path
        
    def generate_inspection_path(
        self,
        equipment_id: str,
        component_ids: Optional[List[str]] = None
    ) -> MaintenancePath:
        path = MaintenancePath()
        
        equipment = self.kg.get_entity(equipment_id)
        
        if component_ids is None:
            for rel, entity in self.kg.get_outgoing_relations(equipment_id, RelationType.CONTAINS):
                component_ids = component_ids or []
                component_ids.append(entity.entity_id)
                
        if not component_ids:
            return path
            
        for comp_id in component_ids:
            component = self.kg.get_entity(comp_id)
            if component:
                task = MaintenanceTask(
                    task_type="inspection",
                    target_component=comp_id,
                    name=f"检查 {component.name}",
                    description=f"目视检查 {component.name} 的状态",
                    estimated_duration=5.0,
                    difficulty_rating=1
                )
                path.steps.append(task)
                
        path.estimated_total_time = sum(t.estimated_duration for t in path.steps)
        path.confidence_score = 0.9
        
        return path
        
    def get_recommendations_for_symptom(
        self,
        symptom_description: str,
        equipment_id: str
    ) -> List[Dict[str, Any]]:
        recommendations = []
        
        faults = self.kg.get_entities_by_type(EntityType.FAULT)
        
        for fault in faults:
            if isinstance(fault, Fault):
                for sym in fault.typical_symptoms:
                    if symptom_description.lower() in sym.lower() or sym.lower() in symptom_description.lower():
                        path = self.generate_fault_repair_path(fault.entity_id, equipment_id)
                        
                        if path:
                            recommendations.append({
                                'fault': fault,
                                'maintenance_path': path,
                                'confidence': 0.7
                            })
                        break
                        
        return sorted(recommendations, key=lambda x: x['confidence'], reverse=True)
