import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time
from collections import deque

from src.embodied_ai.haptic_glove import (
    Finger,
    HandSide,
    FingerState,
    HandState,
    ForceFeedbackCommand,
    EmbodiedAction
)

from src.physics.physics_engine import (
    PhysicsWorld,
    RigidBody,
    BodyType,
    ContactPoint,
    Joint,
    JointType,
    MaterialProperties,
    MaterialType
)

from src.physics.physics_haptic import (
    PhysicsGloveInterface,
    PhysicsGloveState,
    ContactForceHistory
)


class ActionStatus(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ForceConstraintType(Enum):
    MIN_FORCE = "min_force"
    MAX_FORCE = "max_force"
    TARGET_FORCE = "target_force"
    TORQUE_LIMIT = "torque_limit"
    FRICTION_BOUND = "friction_bound"


@dataclass
class ForceConstraint:
    constraint_type: ForceConstraintType = ForceConstraintType.TARGET_FORCE
    
    value: float = 0.0
    
    tolerance: float = 0.05
    
    is_active: bool = True
    
    axis: Optional[np.ndarray] = None
    
    applied_force: float = 0.0
    achieved_value: float = 0.0
    
    history: deque = field(default_factory=lambda: deque(maxlen=100))
    
    def check_achieved(self) -> bool:
        if not self.is_active:
            return True
            
        if self.constraint_type == ForceConstraintType.TARGET_FORCE:
            return abs(self.achieved_value - self.value) < self.tolerance
        elif self.constraint_type == ForceConstraintType.MIN_FORCE:
            return self.achieved_value >= self.value
        elif self.constraint_type == ForceConstraintType.MAX_FORCE:
            return self.achieved_value <= self.value
            
        return True
        
    def record_sample(self, value: float):
        self.achieved_value = value
        self.history.append({
            'timestamp': time.time(),
            'value': value,
            'target': self.value
        })


@dataclass
class PhysicsActionState:
    action: Optional[EmbodiedAction] = None
    
    status: ActionStatus = ActionStatus.PENDING
    
    start_time: float = 0.0
    elapsed_time: float = 0.0
    
    current_step: int = 0
    total_steps: int = 0
    
    time_step: float = 0.01
    step_count: int = 0
    
    force_constraints: List[ForceConstraint] = field(default_factory=list)
    
    current_grip_strength: float = 0.0
    target_grip_strength: float = 0.0
    
    current_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    target_torque: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    contact_force_magnitude: float = 0.0
    friction_force_magnitude: float = 0.0
    
    slip_ratio: float = 0.0
    effective_stiffness: float = 1.0
    
    progress: float = 0.0
    
    error_message: str = ""
    
    physics_statistics: Dict[str, Any] = field(default_factory=dict)


class PhysicsDrivenActionExecutor:
    MAX_SLIP_RATIO = 2.0
    
    STIFFNESS_ADJUSTMENT_RATE = 0.1
    
    TORQUE_INTEGRATION_RATE = 0.05
    
    def __init__(
        self,
        physics_world: PhysicsWorld,
        glove_interface: PhysicsGloveInterface,
        time_step: float = 0.01
    ):
        self.physics_world = physics_world
        self.glove = glove_interface
        self._time_step = time_step
        
        self.current_action: Optional[PhysicsActionState] = None
        
        self.action_queue: deque = deque(maxlen=50)
        
        self.action_history: List[PhysicsActionState] = []
        
        self._action_callbacks: Dict[str, List[Callable]] = {
            'started': [],
            'completed': [],
            'failed': [],
            'progress': []
        }
        
        self._target_body_id: Optional[int] = None
        self._tool_body_id: Optional[int] = None
        
        self._screw_rotation: float = 0.0
        self._screw_target_rotation: float = 0.0
        
        self._pull_distance: float = 0.0
        self._pull_target_distance: float = 0.0
        
    @property
    def time_step(self) -> float:
        return self._time_step
        
    def set_time_step(self, dt: float):
        self._time_step = dt
        
    def set_target_body(self, body_id: int):
        self._target_body_id = body_id
        
    def set_tool_body(self, body_id: int):
        self._tool_body_id = body_id
        
    def add_callback(self, event: str, callback: Callable):
        if event in self._action_callbacks:
            self._action_callbacks[event].append(callback)
            
    def remove_callback(self, event: str, callback: Callable):
        if event in self._action_callbacks and callback in self._action_callbacks[event]:
            self._action_callbacks[event].remove(callback)
            
    def _trigger_callbacks(self, event: str, data: Any):
        if event in self._action_callbacks:
            for callback in self._action_callbacks[event]:
                try:
                    callback(data)
                except Exception:
                    pass
                    
    def prepare_action(
        self,
        action: EmbodiedAction,
        hand_side: HandSide = HandSide.RIGHT
    ) -> PhysicsActionState:
        state = PhysicsActionState(
            action=action,
            status=ActionStatus.PENDING,
            target_grip_strength=action.grip_strength,
            target_torque=np.array(action.torque_feedback) if action.torque_feedback is not None else np.zeros(3),
            time_step=self._time_step
        )
        
        if action.action_type == 'grip':
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.TARGET_FORCE,
                value=action.grip_strength,
                tolerance=0.05
            ))
            
        elif action.action_type == 'release':
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.MAX_FORCE,
                value=0.05,
                tolerance=0.02
            ))
            
        elif action.action_type == 'turn' or action.action_type == 'screw':
            torque = action.force_parameters.get('torque', 0.5)
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.TORQUE_LIMIT,
                value=torque,
                tolerance=0.1
            ))
            
            rotation_count = action.force_parameters.get('rotation_count', 1.0)
            self._screw_target_rotation = rotation_count * 2.0 * np.pi
            self._screw_rotation = 0.0
            state.total_steps = int(self._screw_target_rotation / 0.01)
            
        elif action.action_type == 'pull' or action.action_type == 'push':
            force = action.force_parameters.get('force', 0.5)
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.TARGET_FORCE,
                value=force,
                tolerance=0.1
            ))
            
            if 'distance' in action.force_parameters:
                distance = action.force_parameters['distance']
                self._pull_target_distance = distance
                self._pull_distance = 0.0
                state.total_steps = int(distance / 0.001)
            else:
                state.total_steps = 100
                
        elif action.action_type == 'align':
            state.total_steps = 50
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.MAX_FORCE,
                value=0.3,
                tolerance=0.05
            ))
            
        elif action.action_type == 'insert':
            force = action.force_parameters.get('force', 0.4)
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.MIN_FORCE,
                value=force * 0.5,
                tolerance=0.1
            ))
            state.force_constraints.append(ForceConstraint(
                constraint_type=ForceConstraintType.MAX_FORCE,
                value=force * 1.5,
                tolerance=0.1
            ))
            state.total_steps = 80
            
        else:
            state.total_steps = 30
            
        return state
        
    def enqueue_action(self, action: EmbodiedAction, hand_side: HandSide = HandSide.RIGHT):
        state = self.prepare_action(action, hand_side)
        self.action_queue.append((state, hand_side))
        print(f"[物理动作执行器] 入队动作: {action.action_type}")
        
    def start_action(
        self,
        action: EmbodiedAction,
        hand_side: HandSide = HandSide.RIGHT
    ) -> PhysicsActionState:
        if self.current_action and self.current_action.status == ActionStatus.ACTIVE:
            print(f"[物理动作执行器] 警告: 有活跃动作，先取消")
            self.cancel_current_action()
            
        state = self.prepare_action(action, hand_side)
        self.current_action = state
        
        state.status = ActionStatus.ACTIVE
        state.start_time = time.time()
        
        print(f"[物理动作执行器] 开始动作: {action.action_type}")
        print(f"  目标握力: {state.target_grip_strength}")
        print(f"  目标扭矩: {state.target_torque}")
        
        self._trigger_callbacks('started', state)
        
        return state
        
    def update(self, dt: float = None):
        if dt is None:
            dt = self._time_step
            
        if not self.current_action or self.current_action.status != ActionStatus.ACTIVE:
            if self.action_queue and not self.current_action:
                next_state, hand_side = self.action_queue.popleft()
                self.current_action = next_state
                self.current_action.status = ActionStatus.ACTIVE
                self.current_action.start_time = time.time()
                self._trigger_callbacks('started', self.current_action)
            return
            
        state = self.current_action
        state.elapsed_time = time.time() - state.start_time
        state.step_count += 1
        
        self._update_force_from_physics(state)
        
        self._apply_dynamic_force_adjustment(state)
        
        self._check_action_progress(state)
        
        if state.status == ActionStatus.COMPLETED:
            print(f"[物理动作执行器] 动作完成: {state.action.action_type}")
            print(f"  耗时: {state.elapsed_time:.2f}秒")
            print(f"  步数: {state.step_count}")
            self.action_history.append(state)
            self._trigger_callbacks('completed', state)
            self.current_action = None
            
        elif state.status == ActionStatus.FAILED:
            print(f"[物理动作执行器] 动作失败: {state.action.action_type}")
            print(f"  错误: {state.error_message}")
            self.action_history.append(state)
            self._trigger_callbacks('failed', state)
            self.current_action = None
            
        self._trigger_callbacks('progress', state)
        
    def _update_force_from_physics(self, state: PhysicsActionState):
        hand_side = HandSide.RIGHT
        glove_state = self.glove.get_physics_state(hand_side)
        hand_state = self.glove.get_hand_state(hand_side)
        
        state.current_grip_strength = hand_state.grip_strength
        state.contact_force_magnitude = np.linalg.norm(glove_state.total_contact_force)
        
        effective_force, slip_ratio = self.glove.calculate_environment_reaction_force(
            hand_side,
            np.array([0.0, 0.0, state.current_grip_strength])
        )
        
        state.slip_ratio = slip_ratio
        state.effective_stiffness = 1.0 / max(slip_ratio, 1.0)
        
        for constraint in state.force_constraints:
            if constraint.constraint_type in [ForceConstraintType.TARGET_FORCE, 
                                               ForceConstraintType.MIN_FORCE,
                                               ForceConstraintType.MAX_FORCE]:
                constraint.record_sample(state.current_grip_strength)
            elif constraint.constraint_type == ForceConstraintType.TORQUE_LIMIT:
                constraint.record_sample(np.linalg.norm(state.current_torque))
                
        state.physics_statistics = {
            'contact_depth': glove_state.contact_depth,
            'is_in_contact': glove_state.is_in_contact,
            'contact_material': glove_state.contact_material.value if glove_state.contact_material else None,
            'slip_ratio': slip_ratio,
            'effective_stiffness': state.effective_stiffness
        }
        
    def _apply_dynamic_force_adjustment(self, state: PhysicsActionState):
        action_type = state.action.action_type
        
        if state.slip_ratio > self.MAX_SLIP_RATIO:
            adjustment = 1.0 + (state.slip_ratio - 1.0) * 0.1
            state.target_grip_strength = state.action.grip_strength * adjustment
            state.target_grip_strength = min(state.target_grip_strength, 1.0)
            
        if state.slip_ratio < 0.8 and state.current_grip_strength > state.action.grip_strength:
            state.target_grip_strength *= 0.99
            
        force_error = state.target_grip_strength - state.current_grip_strength
        force_adjustment = force_error * 0.1
        
        new_grip = state.current_grip_strength + force_adjustment
        new_grip = np.clip(new_grip, 0.0, 1.0)
        
        hand_side = HandSide.RIGHT
        hand_state = self.glove.get_hand_state(hand_side)
        
        target_flexion = new_grip
        for finger in hand_state.fingers:
            finger.flexion = target_flexion
            
        self.glove._update_physics_bodies_from_pose(hand_side)
        
        if action_type in ['turn', 'screw']:
            self._update_screw_action(state)
        elif action_type in ['pull', 'push']:
            self._update_translation_action(state)
        elif action_type == 'align':
            self._update_alignment_action(state)
        elif action_type == 'insert':
            self._update_insert_action(state)
            
    def _update_screw_action(self, state: PhysicsActionState):
        if self._target_body_id is None:
            return
            
        target_body = self.physics_world.get_body(self._target_body_id)
        if not target_body:
            return
            
        torque_mag = state.force_constraints[0].value if state.force_constraints else 0.5
        
        if state.slip_ratio > 1.0:
            effective_torque = torque_mag / state.slip_ratio
        else:
            effective_torque = torque_mag
            
        if self._screw_rotation < self._screw_target_rotation:
            rotation_axis = np.array([0.0, 0.0, 1.0])
            torque_vector = rotation_axis * effective_torque * 0.1
            
            target_body.add_torque(torque_vector)
            state.current_torque = torque_vector
            
            rotation_step = effective_torque * self._time_step * 0.5
            self._screw_rotation += rotation_step
            
            state.progress = self._screw_rotation / self._screw_target_rotation
            state.current_step = int(self._screw_rotation / 0.01)
            
    def _update_translation_action(self, state: PhysicsActionState):
        if self._target_body_id is None:
            return
            
        target_body = self.physics_world.get_body(self._target_body_id)
        if not target_body:
            return
            
        direction = np.array(state.action.force_parameters.get('direction', [0, 0, 1]))
        direction = direction / np.linalg.norm(direction)
        
        if state.action.action_type == 'pull':
            direction = -direction
            
        force_mag = state.force_constraints[0].value if state.force_constraints else 0.5
        
        if state.slip_ratio > 1.0:
            effective_force = force_mag / state.slip_ratio
        else:
            effective_force = force_mag
            
        force_vector = direction * effective_force * 10.0
        target_body.add_force(force_vector)
        
        if self._pull_distance < self._pull_target_distance:
            velocity_mag = np.linalg.norm(target_body.linear_velocity)
            self._pull_distance += velocity_mag * self._time_step
            
            state.progress = self._pull_distance / self._pull_target_distance
            state.current_step = int(self._pull_distance / 0.001)
            
    def _update_alignment_action(self, state: PhysicsActionState):
        state.progress = state.step_count / state.total_steps
        state.current_step = state.step_count
        
    def _update_insert_action(self, state: PhysicsActionState):
        state.progress = state.step_count / state.total_steps
        state.current_step = state.step_count
        
    def _check_action_progress(self, state: PhysicsActionState):
        action_type = state.action.action_type
        
        all_constraints_achieved = all(
            c.check_achieved() for c in state.force_constraints if c.is_active
        )
        
        if action_type == 'grip':
            if all_constraints_achieved and state.contact_force_magnitude > 0.1:
                if state.step_count > 5:
                    state.status = ActionStatus.COMPLETED
                    state.progress = 1.0
                    
        elif action_type == 'release':
            if all_constraints_achieved and state.current_grip_strength < 0.05:
                if state.step_count > 3:
                    state.status = ActionStatus.COMPLETED
                    state.progress = 1.0
                    
        elif action_type in ['turn', 'screw']:
            if self._screw_rotation >= self._screw_target_rotation:
                state.status = ActionStatus.COMPLETED
                state.progress = 1.0
                
            if state.slip_ratio > 5.0 and state.step_count > 20:
                state.status = ActionStatus.FAILED
                state.error_message = "打滑过多，无法完成旋转"
                
        elif action_type in ['pull', 'push']:
            if self._pull_distance >= self._pull_target_distance:
                state.status = ActionStatus.COMPLETED
                state.progress = 1.0
                
            if state.slip_ratio > 3.0 and state.step_count > 30:
                if state.contact_force_magnitude < 0.1:
                    state.status = ActionStatus.FAILED
                    state.error_message = "失去接触"
                    
        elif action_type == 'align':
            if state.step_count >= state.total_steps:
                state.status = ActionStatus.COMPLETED
                state.progress = 1.0
                
        elif action_type == 'insert':
            if state.step_count >= state.total_steps:
                state.status = ActionStatus.COMPLETED
                state.progress = 1.0
                
        else:
            if state.step_count >= state.total_steps and all_constraints_achieved:
                state.status = ActionStatus.COMPLETED
                state.progress = 1.0
                
        if state.elapsed_time > 30.0:
            state.status = ActionStatus.FAILED
            state.error_message = "超时"
            
    def cancel_current_action(self):
        if self.current_action and self.current_action.status == ActionStatus.ACTIVE:
            self.current_action.status = ActionStatus.CANCELLED
            self.current_action.progress = state.progress if 'progress' in dir() else 0.0
            print(f"[物理动作执行器] 取消动作: {self.current_action.action.action_type}")
            self.action_history.append(self.current_action)
            self.current_action = None
            
    def get_current_action(self) -> Optional[PhysicsActionState]:
        return self.current_action
        
    def get_action_progress(self) -> float:
        if self.current_action:
            return self.current_action.progress
        return 0.0
        
    def is_action_active(self) -> bool:
        return self.current_action is not None and self.current_action.status == ActionStatus.ACTIVE
        
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'queue_size': len(self.action_queue),
            'history_size': len(self.action_history),
            'current_action_type': self.current_action.action.action_type if self.current_action else None,
            'current_status': self.current_action.status.value if self.current_action else None,
            'current_progress': self.current_action.progress if self.current_action else 0.0,
            'time_step': self._time_step,
            'has_target_body': self._target_body_id is not None,
            'has_tool_body': self._tool_body_id is not None
        }
        
    def clear(self):
        self.cancel_current_action()
        self.action_queue.clear()
        self.action_history.clear()
        self._target_body_id = None
        self._tool_body_id = None


class PhysicsEmbodiedGenerator:
    def __init__(
        self,
        physics_world: PhysicsWorld,
        glove_interface: PhysicsGloveInterface,
        time_step: float = 0.01
    ):
        self.physics_world = physics_world
        self.glove = glove_interface
        self.executor = PhysicsDrivenActionExecutor(
            physics_world,
            glove_interface,
            time_step
        )
        
        self._action_templates: Dict[str, Dict[str, Any]] = {
            'grip': {
                'description': '物理驱动的抓取',
                'grip_strength': 0.6,
                'force_constraints': [
                    {'type': 'target_force', 'value': 0.6, 'tolerance': 0.05}
                ],
                'preconditions': ['hand_near_object', 'in_contact'],
                'estimated_time': 2.0
            },
            'release': {
                'description': '物理驱动的释放',
                'grip_strength': 0.0,
                'force_constraints': [
                    {'type': 'max_force', 'value': 0.05, 'tolerance': 0.02}
                ],
                'preconditions': ['is_gripping'],
                'estimated_time': 1.0
            },
            'screw_tighten': {
                'description': '拧紧螺丝（物理约束）',
                'grip_strength': 0.4,
                'force_parameters': {
                    'torque': 0.8,
                    'rotation_count': 5.0
                },
                'force_constraints': [
                    {'type': 'torque_limit', 'value': 0.8, 'tolerance': 0.1}
                ],
                'preconditions': ['hand_near_object', 'tool_in_hand'],
                'estimated_time': 5.0
            },
            'screw_loosen': {
                'description': '拧松螺丝（物理约束）',
                'grip_strength': 0.4,
                'force_parameters': {
                    'torque': 0.6,
                    'rotation_count': 5.0
                },
                'preconditions': ['hand_near_object', 'tool_in_hand'],
                'estimated_time': 4.0
            },
            'pull_object': {
                'description': '拉动物体（克服摩擦力）',
                'grip_strength': 0.7,
                'force_parameters': {
                    'force': 0.8,
                    'direction': [0, 0, -1],
                    'distance': 0.1
                },
                'force_constraints': [
                    {'type': 'target_force', 'value': 0.8, 'tolerance': 0.1}
                ],
                'preconditions': ['is_gripping', 'in_contact'],
                'estimated_time': 3.0
            },
            'push_object': {
                'description': '推动物体（克服摩擦力）',
                'grip_strength': 0.6,
                'force_parameters': {
                    'force': 0.6,
                    'direction': [0, 0, 1],
                    'distance': 0.1
                },
                'preconditions': ['is_gripping', 'in_contact'],
                'estimated_time': 3.0
            },
            'press_button': {
                'description': '按下按钮（力反馈截止）',
                'grip_strength': 0.3,
                'force_parameters': {
                    'force': 0.2,
                    'direction': [0, 0, 1]
                },
                'force_constraints': [
                    {'type': 'target_force', 'value': 0.2, 'tolerance': 0.05}
                ],
                'preconditions': ['hand_near_button'],
                'estimated_time': 1.5
            },
            'align_parts': {
                'description': '对齐部件（精细力控）',
                'grip_strength': 0.4,
                'force_parameters': {
                    'precision': 'high'
                },
                'force_constraints': [
                    {'type': 'max_force', 'value': 0.3, 'tolerance': 0.05}
                ],
                'preconditions': ['hand_near_object'],
                'estimated_time': 4.0
            },
            'insert_part': {
                'description': '插入部件（卡紧力检测）',
                'grip_strength': 0.5,
                'force_parameters': {
                    'force': 0.5,
                    'direction': [0, 0, 1]
                },
                'force_constraints': [
                    {'type': 'min_force', 'value': 0.25, 'tolerance': 0.05},
                    {'type': 'max_force', 'value': 0.75, 'tolerance': 0.1}
                ],
                'preconditions': ['aligned'],
                'estimated_time': 3.5
            }
        }
        
    def create_physically_constrained_action(
        self,
        action_type: str,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray] = None,
        **kwargs
    ) -> EmbodiedAction:
        template = self._action_templates.get(action_type, {})
        
        grip_strength = kwargs.get('grip_strength', template.get('grip_strength', 0.5))
        
        force_parameters = template.get('force_parameters', {}).copy()
        force_parameters.update(kwargs.get('force_parameters', {}))
        
        action = EmbodiedAction(
            action_id=f"phy_{int(time.time() * 1000)}",
            action_type=action_type,
            target_position=target_position.copy(),
            target_orientation=target_orientation.copy() if target_orientation is not None else np.array([1.0, 0.0, 0.0, 0.0]),
            grip_strength=grip_strength,
            approach_direction=np.array(template.get('preconditions', [0, 0, 1])[:3] if template else [0, 0, 1]),
            force_parameters=force_parameters,
            preconditions=template.get('preconditions', []),
            estimated_time=template.get('estimated_time', 5.0),
            difficulty=kwargs.get('difficulty', 1),
            instructions=kwargs.get('instructions', template.get('description', '')),
            torque_feedback=np.zeros(3)
        )
        
        return action
        
    def generate_physically_constrained_sequence(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[EmbodiedAction]:
        actions = []
        task_lower = task_description.lower()
        
        target_pos = context.get('target_position', np.array([0.0, 0.5, 1.0])) if context else np.array([0.0, 0.5, 1.0])
        target_body_id = context.get('target_body_id')
        
        if '轴承' in task_lower or '更换' in task_lower:
            actions.append(self.create_physically_constrained_action(
                'grip',
                target_pos + np.array([-0.1, 0, 0]),
                grip_strength=0.7,
                instructions='抓取轴承外圈（需克服静摩擦力）'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'pull_object',
                target_pos,
                grip_strength=0.8,
                force_parameters={
                    'force': 0.9,
                    'direction': [0, 0, -1],
                    'distance': 0.15
                },
                instructions='拉出旧轴承（需克服配合阻力）'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'release',
                target_pos + np.array([0, -0.5, 0]),
                instructions='放置旧轴承'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'grip',
                target_pos + np.array([0, -0.5, 0]),
                grip_strength=0.6,
                instructions='抓取新轴承'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'align_parts',
                target_pos,
                grip_strength=0.4,
                instructions='对齐轴承位置（精细力控）'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'insert_part',
                target_pos,
                grip_strength=0.7,
                force_parameters={
                    'force': 0.8,
                    'direction': [0, 0, 1]
                },
                instructions='压入新轴承（需克服过盈配合力）'
            ))
            
        elif '螺丝' in task_lower or '拧紧' in task_lower or 'screw' in task_lower:
            if '拧松' in task_lower or 'loosen' in task_lower:
                action_type = 'screw_loosen'
            else:
                action_type = 'screw_tighten'
                
            actions.append(self.create_physically_constrained_action(
                'grip',
                target_pos,
                grip_strength=0.5,
                instructions='抓取螺丝刀'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'align_parts',
                target_pos,
                grip_strength=0.3,
                instructions='对齐螺丝头'
            ))
            
            actions.append(self.create_physically_constrained_action(
                action_type,
                target_pos,
                grip_strength=0.4,
                force_parameters={
                    'torque': 0.8,
                    'rotation_count': 4.0
                },
                instructions='旋转螺丝（需克服螺纹摩擦力）'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'release',
                target_pos,
                instructions='释放工具'
            ))
            
        elif '按钮' in task_lower or '按下' in task_lower:
            actions.append(self.create_physically_constrained_action(
                'grip',
                target_pos,
                grip_strength=0.3,
                instructions='手指准备'
            ))
            
            actions.append(self.create_physically_constrained_action(
                'press_button',
                target_pos,
                force_parameters={
                    'force': 0.25,
                    'direction': [0, 0, 1]
                },
                instructions='按下按钮（力反馈触发截止）'
            ))
            
        else:
            actions.append(self.create_physically_constrained_action(
                'grip',
                target_pos,
                grip_strength=0.5,
                instructions='标准抓取操作'
            ))
            
        return actions
        
    def start_action(
        self,
        action: EmbodiedAction,
        target_body_id: Optional[int] = None,
        hand_side: HandSide = HandSide.RIGHT
    ):
        if target_body_id is not None:
            self.executor.set_target_body(target_body_id)
            
        return self.executor.start_action(action, hand_side)
        
    def enqueue_action_sequence(
        self,
        actions: List[EmbodiedAction],
        target_body_id: Optional[int] = None,
        hand_side: HandSide = HandSide.RIGHT
    ):
        if target_body_id is not None:
            self.executor.set_target_body(target_body_id)
            
        for action in actions:
            self.executor.enqueue_action(action, hand_side)
            
    def update(self, dt: float = None):
        self.executor.update(dt)
        
    def get_executor(self) -> PhysicsDrivenActionExecutor:
        return self.executor
        
    def get_statistics(self) -> Dict[str, Any]:
        executor_stats = self.executor.get_statistics()
        return {
            'action_templates': len(self._action_templates),
            **executor_stats
        }
