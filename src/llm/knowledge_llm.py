import json
import time
from typing import Dict, Any, Optional, List, Tuple, Set
from dataclasses import dataclass, field
from collections import deque, defaultdict
from enum import Enum

from .llm_interface import (
    LocalLLMInterface,
    LLMChatSession,
    LLMConfig,
    LLMProvider,
    LLMResponse
)

from src.knowledge_graph.entities import (
    Entity,
    EntityType,
    RelationType,
    Equipment,
    Component,
    Part,
    Fault,
    MaintenanceTask,
    Tool
)

from src.knowledge_graph.knowledge_graph import (
    KnowledgeGraph,
    BOMDatabase,
    BOMEntry,
    MaintenancePath,
    MaintenancePathGenerator
)


class ReasoningMode(Enum):
    RULE_BASED = "rule_based"
    LLM_BASED = "llm_based"
    HYBRID = "hybrid"


@dataclass
class SensorReading:
    sensor_type: str
    value: float
    unit: str
    timestamp: float
    min_normal: float
    max_normal: float
    is_anomaly: bool = False
    
    def is_out_of_range(self) -> bool:
        return self.value < self.min_normal or self.value > self.max_normal
        
    def deviation_percent(self) -> float:
        baseline = (self.min_normal + self.max_normal) / 2
        if baseline == 0:
            return 0.0
        return abs(self.value - baseline) / baseline * 100


@dataclass
class CausalChain:
    chain_id: str = ""
    
    observations: List[Dict[str, Any]] = field(default_factory=list)
    intermediate_steps: List[Dict[str, Any]] = field(default_factory=list)
    root_causes: List[Dict[str, Any]] = field(default_factory=list)
    
    confidence: float = 0.0
    reasoning_path: str = ""
    
    recommended_actions: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class AlternativeStrategy:
    strategy_id: str = ""
    
    original_plan_id: str = ""
    
    title: str = ""
    description: str = ""
    
    steps: List[Dict[str, Any]] = field(default_factory=list)
    
    required_tools: List[str] = field(default_factory=list)
    required_parts: List[str] = field(default_factory=list)
    
    risk_assessment: Dict[str, Any] = field(default_factory=dict)
    
    estimated_time_minutes: float = 0.0
    confidence_score: float = 0.0
    
    priority: int = 1


class KnowledgeLLMInterface:
    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        bom_database: BOMDatabase,
        llm_config: Optional[LLMConfig] = None,
        reasoning_mode: ReasoningMode = ReasoningMode.HYBRID
    ):
        self.kg = knowledge_graph
        self.bom = bom_database
        self.reasoning_mode = reasoning_mode
        
        self.llm = LocalLLMInterface(llm_config)
        self.chat_session = LLMChatSession(llm_config)
        
        self.path_generator = MaintenancePathGenerator(knowledge_graph, bom_database)
        
        self._sensor_readings: deque = deque(maxlen=1000)
        self._sensor_baselines: Dict[str, Tuple[float, float]] = {}
        
        self._reasoning_history: deque = deque(maxlen=100)
        
        self._alternative_strategies: Dict[str, AlternativeStrategy] = {}
        
    def set_reasoning_mode(self, mode: ReasoningMode):
        self.reasoning_mode = mode
        
    def register_sensor_baseline(
        self,
        sensor_type: str,
        min_normal: float,
        max_normal: float
    ):
        self._sensor_baselines[sensor_type] = (min_normal, max_normal)
        
    def add_sensor_reading(
        self,
        sensor_type: str,
        value: float,
        unit: str = "",
        timestamp: float = None
    ) -> SensorReading:
        if timestamp is None:
            timestamp = time.time()
            
        baseline = self._sensor_baselines.get(sensor_type)
        
        if baseline:
            min_normal, max_normal = baseline
            is_anomaly = value < min_normal or value > max_normal
        else:
            min_normal = value - value * 0.1
            max_normal = value + value * 0.1
            is_anomaly = False
            
        reading = SensorReading(
            sensor_type=sensor_type,
            value=value,
            unit=unit,
            timestamp=timestamp,
            min_normal=min_normal,
            max_normal=max_normal,
            is_anomaly=is_anomaly
        )
        
        self._sensor_readings.append(reading)
        
        return reading
        
    def get_recent_sensor_readings(
        self,
        sensor_type: Optional[str] = None,
        last_n_seconds: float = 60.0
    ) -> List[SensorReading]:
        current_time = time.time()
        cutoff_time = current_time - last_n_seconds
        
        results = []
        
        for reading in reversed(self._sensor_readings):
            if reading.timestamp < cutoff_time:
                break
                
            if sensor_type is None or reading.sensor_type == sensor_type:
                results.append(reading)
                
        return list(reversed(results))
        
    def retrieve_context_from_kg(
        self,
        query: str,
        entity_type: Optional[EntityType] = None
    ) -> Dict[str, Any]:
        context = {
            'query': query,
            'entities': [],
            'relations': [],
            'faults': [],
            'maintenance_tasks': []
        }
        
        if entity_type:
            entities = self.kg.get_entities_by_type(entity_type)
        else:
            entities = list(self.kg._entities.values())
            
        query_lower = query.lower()
        
        for entity in entities:
            entity_info = entity.to_dict()
            
            if (query_lower in entity.name.lower() or
                query_lower in entity.description.lower() or
                query_lower in entity.display_name.lower()):
                context['entities'].append(entity_info)
                
                outgoing = self.kg.get_outgoing_relations(entity.entity_id)
                for rel, target in outgoing:
                    context['relations'].append({
                        'source': entity.name,
                        'relation': rel.relation_type.name,
                        'target': target.name,
                        'target_type': target.entity_type.name
                    })
                    
        faults = self.kg.get_entities_by_type(EntityType.FAULT)
        for fault in faults:
            if isinstance(fault, Fault):
                for sym in fault.typical_symptoms:
                    if query_lower in sym.lower():
                        context['faults'].append({
                            'name': fault.name,
                            'code': fault.fault_code,
                            'severity': fault.severity,
                            'symptoms': fault.typical_symptoms,
                            'possible_causes': fault.possible_causes,
                            'recommended_actions': fault.recommended_actions
                        })
                        break
                        
        maintenance_tasks = self.kg.get_entities_by_type(EntityType.MAINTENANCE_TASK)
        for task in maintenance_tasks:
            if isinstance(task, MaintenanceTask):
                task_info = task.to_dict()
                if query_lower in task.name.lower() or query_lower in task.description.lower():
                    context['maintenance_tasks'].append(task_info)
                    
        bom_entries = self.bom.search_parts(query)
        for entry in bom_entries:
            context['entities'].append({
                'entity_id': entry.part_number,
                'entity_type': 'BOM_ENTRY',
                'name': entry.part_name,
                'part_number': entry.part_number,
                'quantity': entry.quantity,
                'disassembly_sequence': entry.disassembly_sequence,
                'assembly_sequence': entry.assembly_sequence,
                'tools_required': entry.tools_required
            })
            
        return context
        
    def build_prompt_with_context(
        self,
        user_query: str,
        context: Dict[str, Any]
    ) -> str:
        prompt_parts = [
            "【用户查询】",
            user_query,
            "",
            "【知识图谱上下文】"
        ]
        
        if context['entities']:
            prompt_parts.append("\n相关实体:")
            for i, entity in enumerate(context['entities'][:5], 1):
                prompt_parts.append(f"{i}. {entity.get('name', '未知')}")
                prompt_parts.append(f"   类型: {entity.get('entity_type', '未知')}")
                if 'description' in entity:
                    prompt_parts.append(f"   描述: {entity['description']}")
                    
        if context['relations']:
            prompt_parts.append("\n实体关系:")
            for i, rel in enumerate(context['relations'][:10], 1):
                prompt_parts.append(f"{i}. {rel['source']} --[{rel['relation']}]--> {rel['target']}")
                
        if context['faults']:
            prompt_parts.append("\n相关故障:")
            for i, fault in enumerate(context['faults'][:3], 1):
                prompt_parts.append(f"{i}. {fault['name']} (严重程度: {fault['severity']})")
                prompt_parts.append(f"   症状: {', '.join(fault['symptoms'])}")
                prompt_parts.append(f"   可能原因: {', '.join(fault['possible_causes'])}")
                
        if context['maintenance_tasks']:
            prompt_parts.append("\n相关维修任务:")
            for i, task in enumerate(context['maintenance_tasks'][:3], 1):
                prompt_parts.append(f"{i}. {task.get('name', '未知')}")
                prompt_parts.append(f"   类型: {task.get('task_type', '未知')}")
                if task.get('steps'):
                    prompt_parts.append(f"   步骤数: {len(task['steps'])}")
                    
        sensor_readings = self.get_recent_sensor_readings(last_n_seconds=300.0)
        if sensor_readings:
            prompt_parts.append("\n【近期传感器数据】")
            sensor_summary = defaultdict(list)
            for reading in sensor_readings:
                sensor_summary[reading.sensor_type].append(reading)
                
            for sensor_type, readings in sensor_summary.items():
                if readings:
                    values = [r.value for r in readings]
                    avg_value = sum(values) / len(values)
                    latest = readings[-1]
                    
                    status = "异常" if latest.is_anomaly else "正常"
                    prompt_parts.append(
                        f"- {sensor_type}: 最新值={latest.value}{latest.unit}, "
                        f"平均值={avg_value:.2f}, 状态={status}"
                    )
                    
        prompt_parts.append("\n【回答要求】")
        prompt_parts.append("1. 基于提供的上下文信息回答问题")
        prompt_parts.append("2. 如果信息不足，明确说明需要补充哪些信息")
        prompt_parts.append("3. 给出结构化的建议，包括:")
        prompt_parts.append("   - 可能的原因分析")
        prompt_parts.append("   - 建议的检查步骤")
        prompt_parts.append("   - 推荐的解决方案")
        prompt_parts.append("4. 以清晰的格式输出，便于理解")
        
        return "\n".join(prompt_parts)
        
    def query_with_kg_context(
        self,
        user_query: str,
        entity_type: Optional[EntityType] = None
    ) -> Tuple[LLMResponse, Dict[str, Any]]:
        context = self.retrieve_context_from_kg(user_query, entity_type)
        
        prompt = self.build_prompt_with_context(user_query, context)
        
        if self.reasoning_mode == ReasoningMode.RULE_BASED:
            response = self._rule_based_reasoning(user_query, context)
        else:
            self.llm.set_system_prompt(self._get_industrial_system_prompt())
            response = self.llm.generate(prompt, include_history=True)
            
        reasoning_record = {
            'timestamp': time.time(),
            'query': user_query,
            'context': context,
            'response': response.content,
            'mode': self.reasoning_mode.value
        }
        self._reasoning_history.append(reasoning_record)
        
        return response, context
        
    def _get_industrial_system_prompt(self) -> str:
        return """你是一位专业的工业设备维护智能助手。
你的核心能力包括：
1. 基于知识图谱和BOM数据的设备结构理解
2. 故障诊断和根因分析
3. 维修流程规划和优化
4. 传感器数据解读和异常分析

回答准则：
- 始终基于提供的上下文信息，不要臆断
- 如果信息不足，明确说明缺少什么
- 给出具体、可执行的建议
- 使用专业但易懂的语言
- 优先考虑安全因素

当被问到维修问题时，考虑：
- 设备型号和规格
- 部件拆装顺序
- 所需工具和备件
- 安全操作规程
- 历史故障模式
"""
        
    def _rule_based_reasoning(
        self,
        query: str,
        context: Dict[str, Any]
    ) -> LLMResponse:
        query_lower = query.lower()
        
        response_content = "【基于规则的推理结果】\n\n"
        
        if context['faults']:
            response_content += "检测到相关故障模式：\n"
            for fault in context['faults']:
                response_content += f"\n故障: {fault['name']}\n"
                response_content += f"严重程度: {'★' * fault['severity']}\n"
                response_content += f"典型症状: {', '.join(fault['symptoms'])}\n"
                response_content += f"推荐措施:\n"
                for i, action in enumerate(fault['recommended_actions'], 1):
                    response_content += f"  {i}. {action}\n"
                    
        if context['entities']:
            response_content += "\n相关实体信息：\n"
            for entity in context['entities'][:3]:
                response_content += f"- {entity.get('name', '未知')}\n"
                
        if '异常' in query_lower or '故障' in query_lower:
            sensor_anomalies = [
                r for r in self.get_recent_sensor_readings(last_n_seconds=300)
                if r.is_anomaly
            ]
            
            if sensor_anomalies:
                response_content += "\n【传感器异常检测】\n"
                for anomaly in sensor_anomalies[:5]:
                    response_content += (
                        f"- {anomaly.sensor_type}: {anomaly.value}{anomaly.unit} "
                        f"(正常范围: {anomaly.min_normal}-{anomaly.max_normal})\n"
                    )
                    
        if not context['faults'] and not context['entities']:
            response_content += (
                "未找到直接相关的信息。建议：\n"
                "1. 提供更具体的设备型号\n"
                "2. 描述观察到的具体症状\n"
                "3. 提供近期的传感器数据\n"
            )
            
        response = LLMResponse(
            content=response_content,
            is_mock=True,
            input_tokens=len(query),
            output_tokens=len(response_content)
        )
        
        return response
        
    def perform_causal_reasoning(
        self,
        observations: List[Dict[str, Any]],
        equipment_id: str = ""
    ) -> CausalChain:
        chain = CausalChain(
            chain_id=f"causal_{int(time.time())}",
            observations=observations.copy()
        )
        
        for obs in observations:
            chain.intermediate_steps.append({
                'type': 'observation_analysis',
                'description': f"分析观察: {obs.get('description', obs.get('type', '未知'))}",
                'confidence': 0.8
            })
            
        if equipment_id:
            equipment = self.kg.get_entity(equipment_id)
            if equipment:
                faults = []
                for rel, fault in self.kg.get_incoming_relations(equipment_id, RelationType.HAS_FAULT):
                    if isinstance(fault, Fault):
                        faults.append(fault)
                        
                for obs in observations:
                    obs_symptom = obs.get('description', '').lower()
                    
                    for fault in faults:
                        for sym in fault.typical_symptoms:
                            if sym.lower() in obs_symptom or obs_symptom in sym.lower():
                                chain.root_causes.append({
                                    'fault_id': fault.entity_id,
                                    'name': fault.name,
                                    'severity': fault.severity,
                                    'confidence': 0.7 + 0.1 * fault.severity,
                                    'possible_causes': fault.possible_causes
                                })
                                break
                                
        if not chain.root_causes:
            chain.root_causes.append({
                'name': "未知故障",
                'severity': 1,
                'confidence': 0.5,
                'note': "需要更多信息进行诊断"
            })
            
        chain.confidence = max(
            rc.get('confidence', 0.5)
            for rc in chain.root_causes
        ) if chain.root_causes else 0.3
        
        for cause in chain.root_causes:
            chain.recommended_actions.append({
                'action': f"调查: {cause.get('name', '未知')}",
                'priority': cause.get('severity', 1),
                'details': cause.get('possible_causes', [])
            })
            
        return chain
        
    def detect_obstacle(
        self,
        current_step_idx: int,
        maintenance_path: Optional[MaintenancePath],
        sensor_data: Dict[str, Any]
    ) -> Tuple[bool, str]:
        if not maintenance_path or current_step_idx >= len(maintenance_path.steps):
            return False, ""
            
        current_step = maintenance_path.steps[current_step_idx]
        
        anomalies = [
            (k, v) for k, v in sensor_data.items()
            if isinstance(v, dict) and v.get('is_anomaly')
        ]
        
        if anomalies:
            return True, f"检测到传感器异常: {[k for k, _ in anomalies]}"
            
        if current_step.required_tools:
            pass
            
        return False, ""
        
    def generate_alternative_strategies(
        self,
        original_plan_id: str,
        obstacle_description: str,
        current_status: Dict[str, Any],
        num_alternatives: int = 3
    ) -> List[AlternativeStrategy]:
        strategies = []
        
        context = self.retrieve_context_from_kg(obstacle_description)
        
        if self.reasoning_mode in [ReasoningMode.LLM_BASED, ReasoningMode.HYBRID]:
            prompt = f"""
当前维修计划遇到障碍：
- 原计划ID: {original_plan_id}
- 遇到的问题: {obstacle_description}
- 当前状态: {json.dumps(current_status, ensure_ascii=False)}

请生成{num_alternatives}个备选维修策略，每个策略包含：
1. 策略标题
2. 详细描述
3. 执行步骤
4. 所需工具和零件
5. 风险评估
6. 预计时间
7. 置信度评分

请以JSON数组格式输出。
"""

            response = self.llm.generate(prompt)
            
            if response.parsed_content and isinstance(response.parsed_content, list):
                for i, strategy_data in enumerate(response.parsed_content[:num_alternatives]):
                    strategy = AlternativeStrategy(
                        strategy_id=f"alt_{int(time.time())}_{i}",
                        original_plan_id=original_plan_id,
                        title=strategy_data.get('title', f"备选方案 {i+1}"),
                        description=strategy_data.get('description', ''),
                        steps=strategy_data.get('steps', []),
                        required_tools=strategy_data.get('required_tools', []),
                        required_parts=strategy_data.get('required_parts', []),
                        risk_assessment=strategy_data.get('risk_assessment', {}),
                        estimated_time_minutes=strategy_data.get('estimated_time', 60),
                        confidence_score=strategy_data.get('confidence', 0.5),
                        priority=num_alternatives - i
                    )
                    strategies.append(strategy)
                    
        if not strategies:
            strategies = self._generate_rule_based_alternatives(
                original_plan_id,
                obstacle_description,
                current_status,
                num_alternatives
            )
            
        for strategy in strategies:
            self._alternative_strategies[strategy.strategy_id] = strategy
            
        return sorted(strategies, key=lambda s: s.priority, reverse=True)
        
    def _generate_rule_based_alternatives(
        self,
        original_plan_id: str,
        obstacle_description: str,
        current_status: Dict[str, Any],
        num_alternatives: int
    ) -> List[AlternativeStrategy]:
        strategies = []
        obstacle_lower = obstacle_description.lower()
        
        if '工具' in obstacle_lower or '缺少' in obstacle_lower:
            strategies.append(AlternativeStrategy(
                strategy_id=f"alt_{int(time.time())}_1",
                original_plan_id=original_plan_id,
                title="使用替代工具",
                description="使用现有工具组合替代专用工具",
                steps=[
                    "评估可用工具的适用性",
                    "制定替代操作方案",
                    "进行安全风险评估",
                    "执行替代方案",
                    "检查操作质量"
                ],
                risk_assessment={
                    'level': '中等',
                    'description': "需要熟练技工操作，可能需要更长时间"
                },
                estimated_time_minutes=90,
                confidence_score=0.7,
                priority=3
            ))
            
        if '备件' in obstacle_lower or '零件' in obstacle_lower:
            strategies.append(AlternativeStrategy(
                strategy_id=f"alt_{int(time.time())}_2",
                original_plan_id=original_plan_id,
                title="临时修复方案",
                description="进行临时修复以恢复基本功能",
                steps=[
                    "评估损坏程度",
                    "清理损坏区域",
                    "应用临时修复措施",
                    "测试基本功能",
                    "标记需要后续跟进"
                ],
                risk_assessment={
                    'level': '高',
                    'description': "非永久解决方案，需要尽快安排永久修复"
                },
                estimated_time_minutes=30,
                confidence_score=0.5,
                priority=2
            ))
            
        strategies.append(AlternativeStrategy(
            strategy_id=f"alt_{int(time.time())}_0",
            original_plan_id=original_plan_id,
            title="暂停并重新评估",
            description="暂停当前操作，重新评估情况并制定新计划",
            steps=[
                "记录当前状态",
                "识别障碍根本原因",
                "评估所有可用选项",
                "制定新的执行计划",
                "获取必要资源后再继续"
            ],
            risk_assessment={
                'level': '低',
                'description': "最安全的选择，但会增加停机时间"
            },
            estimated_time_minutes=60,
            confidence_score=0.9,
            priority=1
        ))
        
        return strategies[:num_alternatives]
        
    def get_alternative_strategy(self, strategy_id: str) -> Optional[AlternativeStrategy]:
        return self._alternative_strategies.get(strategy_id)
        
    def execute_strategy(
        self,
        strategy_id: str,
        step_idx: int = 0
    ) -> Dict[str, Any]:
        strategy = self._alternative_strategies.get(strategy_id)
        
        if not strategy:
            return {
                'success': False,
                'message': '策略不存在'
            }
            
        if step_idx >= len(strategy.steps):
            return {
                'success': True,
                'message': '策略执行完成',
                'completed': True
            }
            
        step = strategy.steps[step_idx]
        
        return {
            'success': True,
            'current_step': step_idx + 1,
            'total_steps': len(strategy.steps),
            'step_description': step,
            'strategy_title': strategy.title
        }
        
    def get_stats(self) -> Dict[str, Any]:
        return {
            'reasoning_mode': self.reasoning_mode.value,
            'total_sensor_readings': len(self._sensor_readings),
            'reasoning_history_count': len(self._reasoning_history),
            'alternative_strategies_count': len(self._alternative_strategies),
            'llm_stats': self.llm.get_stats()
        }
