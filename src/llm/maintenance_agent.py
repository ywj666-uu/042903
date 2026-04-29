import json
import time
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import threading

from .llm_interface import (
    LocalLLMInterface,
    LLMChatSession,
    LLMConfig,
    LLMProvider,
    LLMResponse
)

from .knowledge_llm import (
    KnowledgeLLMInterface,
    ReasoningMode,
    SensorReading,
    CausalChain,
    AlternativeStrategy
)

from src.knowledge_graph.entities import (
    EntityType,
    RelationType,
    Equipment,
    Component,
    Fault,
    MaintenanceTask
)

from src.knowledge_graph.knowledge_graph import (
    KnowledgeGraph,
    BOMDatabase,
    MaintenancePath,
    MaintenancePathGenerator
)


class AgentState(Enum):
    IDLE = "idle"
    OBSERVING = "observing"
    DIAGNOSING = "diagnosing"
    PLANNING = "planning"
    EXECUTING = "executing"
    MONITORING = "monitoring"
    ADAPTING = "adapting"
    COMPLETED = "completed"
    ERROR = "error"


class ActionStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class AgentAction:
    action_id: str = ""
    action_type: str = ""
    
    description: str = ""
    detailed_steps: List[Dict[str, Any]] = field(default_factory=list)
    
    required_tools: List[str] = field(default_factory=list)
    required_parts: List[str] = field(default_factory=list)
    
    estimated_duration: float = 0.0
    difficulty: int = 1
    
    prerequisites: List[str] = field(default_factory=list)
    dependent_actions: List[str] = field(default_factory=list)
    
    safety_precautions: List[str] = field(default_factory=list)
    
    status: ActionStatus = ActionStatus.PENDING
    start_time: float = 0.0
    end_time: float = 0.0
    
    result: Dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def start(self):
        self.status = ActionStatus.IN_PROGRESS
        self.start_time = time.time()
        
    def complete(self, result: Dict[str, Any] = None):
        self.status = ActionStatus.COMPLETED
        self.end_time = time.time()
        if result:
            self.result = result
            
    def fail(self, error_message: str):
        self.status = ActionStatus.FAILED
        self.end_time = time.time()
        self.error_message = error_message
        
    def get_duration(self) -> float:
        if self.end_time > 0 and self.start_time > 0:
            return self.end_time - self.start_time
        if self.status == ActionStatus.IN_PROGRESS:
            return time.time() - self.start_time
        return 0.0


@dataclass
class AgentGoal:
    goal_id: str = ""
    goal_type: str = ""
    
    description: str = ""
    priority: int = 1
    
    required_conditions: Dict[str, Any] = field(default_factory=dict)
    success_criteria: Dict[str, Any] = field(default_factory=dict)
    
    actions: List[AgentAction] = field(default_factory=list)
    
    parent_goal_id: Optional[str] = None
    sub_goals: List[str] = field(default_factory=list)
    
    start_time: float = 0.0
    deadline: float = 0.0
    
    is_achieved: bool = False
    achievement_time: float = 0.0


@dataclass
class EnvironmentObservation:
    observation_id: str = ""
    timestamp: float = field(default_factory=time.time)
    
    sensor_data: Dict[str, SensorReading] = field(default_factory=dict)
    
    visual_features: Dict[str, Any] = field(default_factory=dict)
    
    semantic_map_regions: List[Dict[str, Any]] = field(default_factory=list)
    
    equipment_status: Dict[str, str] = field(default_factory=dict)
    
    anomalies: List[Dict[str, Any]] = field(default_factory=dict)
    
    user_input: Optional[str] = None


class MaintenanceAgent:
    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        bom_database: BOMDatabase,
        llm_config: Optional[LLMConfig] = None,
        reasoning_mode: ReasoningMode = ReasoningMode.HYBRID
    ):
        self.kg = knowledge_graph
        self.bom = bom_database
        
        self.knowledge_llm = KnowledgeLLMInterface(
            knowledge_graph,
            bom_database,
            llm_config,
            reasoning_mode
        )
        
        self.state = AgentState.IDLE
        self.current_goal: Optional[AgentGoal] = None
        self.current_action_index: int = 0
        
        self._goal_history: deque = deque(maxlen=100)
        self._action_history: deque = deque(maxlen=500)
        self._observation_history: deque = deque(maxlen=100)
        
        self._sensor_callbacks: Dict[str, Callable] = {}
        
        self._execution_lock = threading.Lock()
        
        self._current_maintenance_path: Optional[MaintenancePath] = None
        self._alternative_strategies: List[AlternativeStrategy] = []
        
        self._state_change_callbacks: List[Callable] = []
        
    def add_state_change_callback(self, callback: Callable):
        self._state_change_callbacks.append(callback)
        
    def _notify_state_change(self, old_state: AgentState, new_state: AgentState):
        for callback in self._state_change_callbacks:
            try:
                callback(old_state, new_state)
            except Exception:
                pass
                
    def set_state(self, new_state: AgentState):
        old_state = self.state
        self.state = new_state
        self._notify_state_change(old_state, new_state)
        
    def register_sensor_callback(
        self,
        sensor_type: str,
        callback: Callable[[SensorReading], None]
    ):
        self._sensor_callbacks[sensor_type] = callback
        
    def add_sensor_reading(
        self,
        sensor_type: str,
        value: float,
        unit: str = ""
    ) -> SensorReading:
        reading = self.knowledge_llm.add_sensor_reading(sensor_type, value, unit)
        
        if sensor_type in self._sensor_callbacks:
            try:
                self._sensor_callbacks[sensor_type](reading)
            except Exception:
                pass
                
        if reading.is_anomaly and self.state in [AgentState.IDLE, AgentState.MONITORING]:
            self._on_anomaly_detected(reading)
            
        return reading
        
    def _on_anomaly_detected(self, reading: SensorReading):
        print(f"[Agent] 检测到异常: {reading.sensor_type} = {reading.value}{reading.unit}")
        
        if self.state == AgentState.IDLE:
            self.set_state(AgentState.OBSERVING)
            
    def observe_environment(self) -> EnvironmentObservation:
        self.set_state(AgentState.OBSERVING)
        
        observation = EnvironmentObservation()
        
        recent_readings = self.knowledge_llm.get_recent_sensor_readings(last_n_seconds=300)
        for reading in recent_readings:
            observation.sensor_data[reading.sensor_type] = reading
            if reading.is_anomaly:
                observation.anomalies.append({
                    'sensor_type': reading.sensor_type,
                    'value': reading.value,
                    'unit': reading.unit,
                    'deviation': reading.deviation_percent(),
                    'timestamp': reading.timestamp
                })
                
        self._observation_history.append(observation)
        
        return observation
        
    def diagnose(
        self,
        observation: EnvironmentObservation,
        equipment_id: str = ""
    ) -> Tuple[CausalChain, Dict[str, Any]]:
        self.set_state(AgentState.DIAGNOSING)
        
        observations_list = []
        for anomaly in observation.anomalies:
            observations_list.append({
                'type': anomaly['sensor_type'],
                'value': anomaly['value'],
                'description': f"{anomaly['sensor_type']}异常: {anomaly['value']}{anomaly['unit']}"
            })
            
        if observation.user_input:
            observations_list.append({
                'type': 'user_input',
                'description': observation.user_input
            })
            
        if not observations_list:
            observations_list.append({
                'type': 'general',
                'description': '设备状态检查'
            })
            
        causal_chain = self.knowledge_llm.perform_causal_reasoning(
            observations_list,
            equipment_id
        )
        
        context = {}
        if self.knowledge_llm.reasoning_mode != ReasoningMode.RULE_BASED:
            query = self._build_diagnosis_query(observation, equipment_id)
            response, context = self.knowledge_llm.query_with_kg_context(query)
            
            if response.parsed_content:
                if 'confidence' in response.parsed_content:
                    causal_chain.confidence = response.parsed_content['confidence']
                if 'recommended_actions' in response.parsed_content:
                    causal_chain.recommended_actions = [
                        {'action': a, 'priority': i+1}
                        for i, a in enumerate(response.parsed_content['recommended_actions'])
                    ]
                    
        return causal_chain, context
        
    def _build_diagnosis_query(
        self,
        observation: EnvironmentObservation,
        equipment_id: str
    ) -> str:
        query_parts = ["请诊断以下设备问题：\n"]
        
        if equipment_id:
            equipment = self.kg.get_entity(equipment_id)
            if equipment:
                query_parts.append(f"设备: {equipment.name}")
                if hasattr(equipment, 'model_number'):
                    query_parts.append(f"型号: {equipment.model_number}")
                    
        if observation.anomalies:
            query_parts.append("\n检测到的异常:")
            for i, anomaly in enumerate(observation.anomalies, 1):
                query_parts.append(
                    f"{i}. {anomaly['sensor_type']}: {anomaly['value']}{anomaly['unit']} "
                    f"(偏离: {anomaly['deviation']:.1f}%)"
                )
                
        if observation.user_input:
            query_parts.append(f"\n用户描述: {observation.user_input}")
            
        query_parts.append("\n请提供：")
        query_parts.append("1. 最可能的故障原因")
        query_parts.append("2. 置信度评估")
        query_parts.append("3. 推荐的检查步骤")
        query_parts.append("4. 初步维修建议")
        
        return "\n".join(query_parts)
        
    def plan_maintenance(
        self,
        causal_chain: CausalChain,
        equipment_id: str = ""
    ) -> AgentGoal:
        self.set_state(AgentState.PLANNING)
        
        goal = AgentGoal(
            goal_id=f"goal_{int(time.time())}",
            goal_type="maintenance",
            description=f"维修任务: 解决检测到的故障",
            priority=3 if causal_chain.confidence > 0.8 else 2
        )
        
        generator = MaintenancePathGenerator(self.kg, self.bom)
        
        if causal_chain.root_causes:
            for cause in causal_chain.root_causes:
                fault_id = cause.get('fault_id')
                
                if fault_id:
                    path = generator.generate_fault_repair_path(fault_id, equipment_id)
                    if path:
                        self._current_maintenance_path = path
                        goal.actions = self._path_to_actions(path)
                        break
                        
        if not goal.actions and causal_chain.recommended_actions:
            for i, rec in enumerate(causal_chain.recommended_actions):
                action = AgentAction(
                    action_id=f"action_{int(time.time())}_{i}",
                    action_type="inspection",
                    description=rec.get('action', f"检查步骤 {i+1}"),
                    detailed_steps=[{'description': rec.get('action', '')}],
                    difficulty=rec.get('priority', 1),
                    estimated_duration=10.0
                )
                goal.actions.append(action)
                
        if not goal.actions:
            goal.actions.append(AgentAction(
                action_id=f"action_{int(time.time())}",
                action_type="inspection",
                description="目视检查设备状态",
                detailed_steps=[
                    {'description': '检查设备外观是否有明显损坏'},
                    {'description': '检查连接是否松动'},
                    {'description': '记录观察到的任何异常'}
                ],
                difficulty=1,
                estimated_duration=5.0
            ))
            
        self.current_goal = goal
        self.current_action_index = 0
        
        self._goal_history.append(goal)
        
        return goal
        
    def _path_to_actions(self, path: MaintenancePath) -> List[AgentAction]:
        actions = []
        
        for i, step in enumerate(path.steps):
            action = AgentAction(
                action_id=f"path_action_{i}_{int(time.time())}",
                action_type=step.task_type,
                description=step.name,
                detailed_steps=step.steps if step.steps else [{'description': step.description}],
                required_tools=list(step.required_tools),
                required_parts=list(step.required_parts),
                safety_precautions=step.safety_precautions,
                difficulty=step.difficulty_rating,
                estimated_duration=step.estimated_duration
            )
            actions.append(action)
            
        return actions
        
    def execute_next_action(self) -> Tuple[Optional[AgentAction], bool]:
        if not self.current_goal:
            return None, False
            
        if self.current_action_index >= len(self.current_goal.actions):
            self._complete_goal()
            return None, False
            
        self.set_state(AgentState.EXECUTING)
        
        action = self.current_goal.actions[self.current_action_index]
        action.start()
        
        print(f"[Agent] 执行动作: {action.description}")
        
        success, result = self._simulate_action_execution(action)
        
        if success:
            action.complete(result)
            self.current_action_index += 1
            
            if self.current_action_index >= len(self.current_goal.actions):
                self._complete_goal()
                is_complete = True
            else:
                is_complete = False
        else:
            action.fail(result.get('error', '未知错误'))
            self.set_state(AgentState.ADAPTING)
            
            adaptation_success = self._adapt_to_failure(action, result)
            
            if not adaptation_success:
                self.set_state(AgentState.ERROR)
                return action, False
                
            is_complete = False
            
        self._action_history.append(action)
        
        return action, self.current_goal.is_achieved if self.current_goal else is_complete
        
    def _simulate_action_execution(
        self,
        action: AgentAction
    ) -> Tuple[bool, Dict[str, Any]]:
        import random
        
        failure_chance = 0.1
        
        if self._check_for_obstacles(action):
            failure_chance = 0.8
            
        if random.random() < failure_chance:
            error_types = [
                "所需工具不可用",
                "零件型号不匹配",
                "操作空间不足",
                "发现额外损坏需要处理"
            ]
            return False, {'error': random.choice(error_types)}
            
        return True, {
            'duration': action.estimated_duration * (0.8 + random.random() * 0.4),
            'quality': 'good',
            'notes': '动作执行成功'
        }
        
    def _check_for_obstacles(self, action: AgentAction) -> bool:
        if self._current_maintenance_path:
            sensor_data = {}
            
            recent_readings = self.knowledge_llm.get_recent_sensor_readings(last_n_seconds=60)
            for reading in recent_readings:
                sensor_data[reading.sensor_type] = {
                    'value': reading.value,
                    'is_anomaly': reading.is_anomaly
                }
                
            has_obstacle, desc = self.knowledge_llm.detect_obstacle(
                self.current_action_index,
                self._current_maintenance_path,
                sensor_data
            )
            
            return has_obstacle
            
        return False
        
    def _adapt_to_failure(
        self,
        failed_action: AgentAction,
        failure_info: Dict[str, Any]
    ) -> bool:
        print(f"[Agent] 动作失败，正在生成备选方案...")
        
        obstacle_description = failure_info.get('error', '未知障碍')
        
        current_status = {
            'failed_action': failed_action.description,
            'completed_steps': self.current_action_index,
            'total_steps': len(self.current_goal.actions) if self.current_goal else 0,
            'error_message': obstacle_description
        }
        
        strategies = self.knowledge_llm.generate_alternative_strategies(
            failed_action.action_id,
            obstacle_description,
            current_status,
            num_alternatives=3
        )
        
        self._alternative_strategies = strategies
        
        if strategies:
            best_strategy = strategies[0]
            print(f"[Agent] 选择备选方案: {best_strategy.title}")
            
            new_actions = []
            for i, step in enumerate(best_strategy.steps):
                action = AgentAction(
                    action_id=f"alt_action_{int(time.time())}_{i}",
                    action_type="adaptation",
                    description=step.get('description', f"备选步骤 {i+1}"),
                    detailed_steps=[step] if isinstance(step, dict) else [{'description': str(step)}],
                    required_tools=best_strategy.required_tools,
                    required_parts=best_strategy.required_parts,
                    difficulty=2,
                    estimated_duration=best_strategy.estimated_time_minutes / max(len(best_strategy.steps), 1)
                )
                new_actions.append(action)
                
            if self.current_goal:
                remaining = self.current_goal.actions[self.current_action_index + 1:]
                self.current_goal.actions = (
                    self.current_goal.actions[:self.current_action_index] +
                    new_actions +
                    remaining
                )
                
            return True
            
        return False
        
    def _complete_goal(self):
        if self.current_goal:
            self.current_goal.is_achieved = True
            self.current_goal.achievement_time = time.time()
            
        self.set_state(AgentState.COMPLETED)
        print("[Agent] 目标已完成！")
        
    def monitor_execution(self) -> Dict[str, Any]:
        self.set_state(AgentState.MONITORING)
        
        observation = self.observe_environment()
        
        monitor_result = {
            'timestamp': time.time(),
            'state': self.state.value,
            'sensor_status': 'normal',
            'anomalies': observation.anomalies,
            'progress': self._get_progress()
        }
        
        if observation.anomalies:
            monitor_result['sensor_status'] = 'warning'
            
            if self.state == AgentState.MONITORING:
                self._on_anomaly_detected(observation.anomalies[0] if observation.anomalies else None)
                
        return monitor_result
        
    def _get_progress(self) -> Dict[str, Any]:
        if not self.current_goal:
            return {'status': 'idle'}
            
        total = len(self.current_goal.actions)
        completed = sum(
            1 for a in self.current_goal.actions
            if a.status == ActionStatus.COMPLETED
        )
        failed = sum(
            1 for a in self.current_goal.actions
            if a.status == ActionStatus.FAILED
        )
        in_progress = sum(
            1 for a in self.current_goal.actions
            if a.status == ActionStatus.IN_PROGRESS
        )
        
        return {
            'status': 'active',
            'goal_description': self.current_goal.description,
            'total_actions': total,
            'completed': completed,
            'failed': failed,
            'in_progress': in_progress,
            'current_index': self.current_action_index,
            'percentage': (completed / total * 100) if total > 0 else 0
        }
        
    def set_user_observation(self, description: str):
        if self._observation_history:
            latest = self._observation_history[-1]
            latest.user_input = description
        else:
            obs = EnvironmentObservation()
            obs.user_input = description
            self._observation_history.append(obs)
            
    def get_current_action(self) -> Optional[AgentAction]:
        if self.current_goal and 0 <= self.current_action_index < len(self.current_goal.actions):
            return self.current_goal.actions[self.current_action_index]
        return None
        
    def get_stats(self) -> Dict[str, Any]:
        return {
            'agent_state': self.state.value,
            'goals_completed': sum(1 for g in self._goal_history if g.is_achieved),
            'total_goals': len(self._goal_history),
            'actions_executed': len(self._action_history),
            'knowledge_llm_stats': self.knowledge_llm.get_stats(),
            'current_progress': self._get_progress()
        }
        
    def reset(self):
        self.state = AgentState.IDLE
        self.current_goal = None
        self.current_action_index = 0
        self._current_maintenance_path = None
        self._alternative_strategies.clear()
        
    def run_maintenance_cycle(
        self,
        equipment_id: str = "",
        user_description: str = ""
    ) -> Dict[str, Any]:
        print("[Agent] 开始维修周期...")
        
        if user_description:
            self.set_user_observation(user_description)
            
        observation = self.observe_environment()
        print(f"[Agent] 完成环境观察，发现 {len(observation.anomalies)} 个异常")
        
        causal_chain, context = self.diagnose(observation, equipment_id)
        print(f"[Agent] 诊断完成，置信度: {causal_chain.confidence:.0%}")
        
        for cause in causal_chain.root_causes:
            print(f"  - 可能原因: {cause.get('name', '未知')}")
            
        goal = self.plan_maintenance(causal_chain, equipment_id)
        print(f"[Agent] 计划完成，共 {len(goal.actions)} 个步骤")
        
        results = {
            'observation': observation,
            'causal_chain': causal_chain,
            'goal': goal,
            'actions_executed': [],
            'success': True
        }
        
        while True:
            action, is_complete = self.execute_next_action()
            
            if action is None:
                break
                
            results['actions_executed'].append({
                'action': action,
                'status': action.status.value
            })
            
            if action.status == ActionStatus.FAILED:
                results['success'] = False
                print(f"[Agent] 动作失败: {action.error_message}")
                
                if self.state == AgentState.ERROR:
                    print("[Agent] 无法继续，终止执行")
                    break
                    
            if is_complete:
                break
                
        results['final_state'] = self.state.value
        results['stats'] = self.get_stats()
        
        return results
