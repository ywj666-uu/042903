import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import time
import math


class Finger(Enum):
    THUMB = 0
    INDEX = 1
    MIDDLE = 2
    RING = 3
    PINKY = 4


class HandSide(Enum):
    LEFT = 0
    RIGHT = 1


@dataclass
class FingerState:
    finger: Finger = Finger.INDEX
    
    flexion: float = 0.0
    abduction: float = 0.0
    
    force_normal: float = 0.0
    force_tangential: float = 0.0
    
    vibration_frequency: float = 0.0
    vibration_amplitude: float = 0.0
    
    temperature: float = 25.0
    
    joint_angles: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    
    is_touching: bool = False
    contact_material: int = 0


@dataclass
class HandState:
    hand_side: HandSide = HandSide.RIGHT
    
    fingers: List[FingerState] = field(default_factory=lambda: [
        FingerState(finger=Finger.THUMB),
        FingerState(finger=Finger.INDEX),
        FingerState(finger=Finger.MIDDLE),
        FingerState(finger=Finger.RING),
        FingerState(finger=Finger.PINKY)
    ])
    
    wrist_rotation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    wrist_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    palm_force: float = 0.0
    grip_strength: float = 0.0
    
    gesture_class: int = 0
    gesture_confidence: float = 0.0
    
    timestamp: float = field(default_factory=time.time)
    
    def get_finger(self, finger: Finger) -> FingerState:
        return self.fingers[finger.value]
        
    def get_pinching_fingers(self) -> Tuple[Optional[FingerState], Optional[FingerState]]:
        thumb = self.get_finger(Finger.THUMB)
        index = self.get_finger(Finger.INDEX)
        
        if thumb.is_touching and index.is_touching:
            return thumb, index
            
        return None, None
        
    def calculate_grip_force(self) -> float:
        total_force = self.palm_force
        
        for finger in self.fingers:
            total_force += finger.force_normal
            
        self.grip_strength = total_force
        return total_force


@dataclass
class ForceFeedbackCommand:
    command_id: int = 0
    
    finger: Optional[Finger] = None
    all_fingers: bool = False
    
    vibration_frequency: float = 0.0
    vibration_amplitude: float = 0.0
    vibration_duration: float = 0.0
    
    force_feedback: float = 0.0
    stiffness: float = 0.5
    
    temperature_target: Optional[float] = None
    
    is_haptic_rendering: bool = False
    material_type: int = 0
    
    start_time: float = field(default_factory=time.time)


@dataclass
class EmbodiedAction:
    action_id: str = ""
    action_type: str = ""
    
    target_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    target_orientation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    
    force_parameters: Dict[str, float] = field(default_factory=dict)
    
    grip_strength: float = 0.0
    approach_direction: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    
    target_object_id: Optional[str] = None
    target_tool_id: Optional[str] = None
    
    preconditions: List[str] = field(default_factory=list)
    
    estimated_time: float = 5.0
    difficulty: int = 1
    
    instructions: str = ""
    torque_feedback: np.ndarray = field(default_factory=lambda: np.zeros(3))


class HapticGloveInterface:
    VIBRATION_BUZZ = 100.0
    VIBRATION_RUMBLE = 50.0
    VIBRATION_TAP = 200.0
    
    FORCE_SOFT = 0.3
    FORCE_MEDIUM = 0.6
    FORCE_HARD = 0.9
    
    MATERIAL_PROPERTIES = {
        0: {'stiffness': 0.5, 'friction': 0.3, 'vibration_damping': 0.8},
        1: {'stiffness': 0.9, 'friction': 0.2, 'vibration_damping': 0.3},
        2: {'stiffness': 0.7, 'friction': 0.4, 'vibration_damping': 0.5},
        3: {'stiffness': 0.95, 'friction': 0.3, 'vibration_damping': 0.2},
        4: {'stiffness': 0.3, 'friction': 0.8, 'vibration_damping': 0.9},
        5: {'stiffness': 0.2, 'friction': 0.6, 'vibration_damping': 0.85},
        6: {'stiffness': 0.85, 'friction': 0.5, 'vibration_damping': 0.4},
        7: {'stiffness': 0.4, 'friction': 0.1, 'vibration_damping': 0.6},
    }

    def __init__(self, use_simulation: bool = True):
        self.use_simulation = use_simulation
        
        self.left_hand: HandState = HandState(hand_side=HandSide.LEFT)
        self.right_hand: HandState = HandState(hand_side=HandSide.RIGHT)
        
        self._command_queue: deque = deque(maxlen=100)
        self._active_commands: List[ForceFeedbackCommand] = []
        
        self._hand_history: deque = deque(maxlen=100)
        
        self._grip_threshold = 0.3
        self._release_threshold = 0.1
        
        self._is_gripping: bool = False
        self._grip_start_time: float = 0.0
        
        self._last_update_time: float = time.time()
        
    def get_hand_state(self, hand_side: HandSide) -> HandState:
        if hand_side == HandSide.LEFT:
            return self.left_hand
        else:
            return self.right_hand
            
    def set_hand_pose(
        self,
        hand_side: HandSide,
        wrist_position: np.ndarray,
        wrist_rotation: np.ndarray,
        finger_flexions: Optional[List[float]] = None
    ):
        hand = self.get_hand_state(hand_side)
        
        hand.wrist_position = wrist_position.copy()
        hand.wrist_rotation = wrist_rotation.copy()
        hand.timestamp = time.time()
        
        if finger_flexions is not None:
            for i, flexion in enumerate(finger_flexions):
                if i < len(hand.fingers):
                    hand.fingers[i].flexion = np.clip(flexion, 0.0, 1.0)
                    
        self._hand_history.append({
            'timestamp': time.time(),
            'hand_side': hand_side,
            'wrist_position': wrist_position.copy(),
            'wrist_rotation': wrist_rotation.copy()
        })
        
    def set_force_feedback(
        self,
        hand_side: HandSide,
        finger: Optional[Finger],
        force_normal: float,
        vibration_frequency: float = 0.0,
        vibration_amplitude: float = 0.0,
        duration: float = 0.5
    ):
        command = ForceFeedbackCommand(
            finger=finger,
            all_fingers=finger is None,
            vibration_frequency=vibration_frequency,
            vibration_amplitude=vibration_amplitude,
            vibration_duration=duration,
            force_feedback=force_normal
        )
        
        self._command_queue.append(command)
        self._active_commands.append(command)
        
    def set_material_feedback(
        self,
        hand_side: HandSide,
        material_type: int,
        contact_force: float
    ):
        properties = self.MATERIAL_PROPERTIES.get(
            material_type,
            self.MATERIAL_PROPERTIES[0]
        )
        
        stiffness = properties['stiffness']
        friction = properties['friction']
        
        vibration_freq = 50.0 + contact_force * 200.0 * (1 - properties['vibration_damping'])
        vibration_amp = contact_force * 0.5 * friction
        
        self.set_force_feedback(
            hand_side,
            None,
            force_normal=contact_force * stiffness,
            vibration_frequency=vibration_freq,
            vibration_amplitude=vibration_amp,
            duration=0.1
        )
        
    def play_buzz(
        self,
        hand_side: HandSide,
        finger: Optional[Finger] = None,
        intensity: float = 0.5
    ):
        self.set_force_feedback(
            hand_side,
            finger,
            force_normal=intensity * 0.3,
            vibration_frequency=self.VIBRATION_BUZZ,
            vibration_amplitude=intensity,
            duration=0.2
        )
        
    def play_rumble(
        self,
        hand_side: HandSide,
        intensity: float = 0.5
    ):
        self.set_force_feedback(
            hand_side,
            None,
            force_normal=intensity * 0.5,
            vibration_frequency=self.VIBRATION_RUMBLE,
            vibration_amplitude=intensity,
            duration=0.3
        )
        
    def play_tap(
        self,
        hand_side: HandSide,
        finger: Optional[Finger] = None
    ):
        self.set_force_feedback(
            hand_side,
            finger,
            force_normal=0.2,
            vibration_frequency=self.VIBRATION_TAP,
            vibration_amplitude=0.3,
            duration=0.1
        )
        
    def detect_grip_event(self, hand_side: HandSide) -> Tuple[bool, bool]:
        hand = self.get_hand_state(hand_side)
        
        grip_force = hand.calculate_grip_force()
        
        is_gripping_now = grip_force > self._grip_threshold
        was_gripping = self._is_gripping
        
        grip_started = is_gripping_now and not was_gripping
        grip_released = not is_gripping_now and was_gripping
        
        if grip_started:
            self._is_gripping = True
            self._grip_start_time = time.time()
            
        if grip_released:
            self._is_gripping = False
            
        return grip_started, grip_released
        
    def get_grip_duration(self) -> float:
        if self._is_gripping:
            return time.time() - self._grip_start_time
        return 0.0
        
    def update(self):
        current_time = time.time()
        dt = current_time - self._last_update_time
        self._last_update_time = current_time
        
        expired_commands = []
        for cmd in self._active_commands:
            elapsed = current_time - cmd.start_time
            
            if elapsed > cmd.vibration_duration:
                expired_commands.append(cmd)
                
        for cmd in expired_commands:
            if cmd in self._active_commands:
                self._active_commands.remove(cmd)
                
        if self.use_simulation:
            self._simulate_hardware()
            
    def _simulate_hardware(self):
        for hand in [self.left_hand, self.right_hand]:
            total_flexion = sum(f.flexion for f in hand.fingers)
            
            if total_flexion > 3.5:
                hand.gesture_class = 1
                hand.gesture_confidence = 0.8
            elif total_flexion < 1.0:
                hand.gesture_class = 2
                hand.gesture_confidence = 0.75
            else:
                hand.gesture_class = 0
                hand.gesture_confidence = 0.5
                
            if self._active_commands:
                for cmd in self._active_commands:
                    if cmd.all_fingers:
                        for finger in hand.fingers:
                            finger.force_normal = cmd.force_feedback
                            finger.vibration_frequency = cmd.vibration_frequency
                            finger.vibration_amplitude = cmd.vibration_amplitude
                    elif cmd.finger is not None:
                        finger = hand.get_finger(cmd.finger)
                        finger.force_normal = cmd.force_feedback
                        finger.vibration_frequency = cmd.vibration_frequency
                        finger.vibration_amplitude = cmd.vibration_amplitude
                        
    def get_recent_hand_motion(
        self,
        hand_side: HandSide,
        last_n_seconds: float = 1.0
    ) -> List[Dict[str, Any]]:
        current_time = time.time()
        cutoff_time = current_time - last_n_seconds
        
        recent_frames = []
        for frame in reversed(self._hand_history):
            if frame['timestamp'] >= cutoff_time and frame['hand_side'] == hand_side:
                recent_frames.append(frame)
            else:
                break
                
        return list(reversed(recent_frames))
        
    def calculate_hand_velocity(
        self,
        hand_side: HandSide
    ) -> Tuple[np.ndarray, np.ndarray]:
        recent = self.get_recent_hand_motion(hand_side, 0.1)
        
        if len(recent) < 2:
            return np.zeros(3), np.zeros(3)
            
        pos0 = recent[0]['wrist_position']
        pos1 = recent[-1]['wrist_position']
        
        rot0 = recent[0]['wrist_rotation']
        rot1 = recent[-1]['wrist_rotation']
        
        dt = recent[-1]['timestamp'] - recent[0]['timestamp']
        
        if dt > 0:
            velocity = (pos1 - pos0) / dt
            angular_velocity = (rot1 - rot0) / dt
        else:
            velocity = np.zeros(3)
            angular_velocity = np.zeros(3)
            
        return velocity, angular_velocity
        
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'left_hand_grip': self.left_hand.grip_strength,
            'right_hand_grip': self.right_hand.grip_strength,
            'is_gripping': self._is_gripping,
            'grip_duration': self.get_grip_duration(),
            'pending_commands': len(self._command_queue),
            'active_commands': len(self._active_commands),
            'history_frames': len(self._hand_history)
        }
        
    def reset(self):
        self.left_hand = HandState(hand_side=HandSide.LEFT)
        self.right_hand = HandState(hand_side=HandSide.RIGHT)
        self._command_queue.clear()
        self._active_commands.clear()
        self._hand_history.clear()
        self._is_gripping = False
        self._grip_start_time = 0.0


class EmbodiedInstructionGenerator:
    def __init__(
        self,
        glove_interface: Optional[HapticGloveInterface] = None,
        llm_session: Optional[object] = None
    ):
        self.glove = glove_interface or HapticGloveInterface()
        self.llm_session = llm_session
        
        self._action_templates: Dict[str, Dict[str, Any]] = {
            'grip': {
                'description': '抓取物体',
                'grip_strength': 0.6,
                'approach_direction': [0, 0, 1],
                'preconditions': ['hand_near_object'],
                'estimated_time': 2.0
            },
            'release': {
                'description': '释放物体',
                'grip_strength': 0.0,
                'preconditions': ['is_gripping'],
                'estimated_time': 1.0
            },
            'turn': {
                'description': '旋转操作',
                'force_parameters': {'torque': 0.5},
                'preconditions': ['is_gripping'],
                'estimated_time': 3.0
            },
            'pull': {
                'description': '拉动操作',
                'force_parameters': {'force': 0.7, 'direction': [0, 0, -1]},
                'preconditions': ['is_gripping'],
                'estimated_time': 2.0
            },
            'push': {
                'description': '推动操作',
                'force_parameters': {'force': 0.6, 'direction': [0, 0, 1]},
                'preconditions': ['is_gripping'],
                'estimated_time': 2.0
            },
            'screw': {
                'description': '拧紧/拧松螺丝',
                'force_parameters': {'torque': 0.8, 'rotation_count': 3},
                'preconditions': ['hand_near_object', 'tool_in_hand'],
                'estimated_time': 5.0
            },
            'align': {
                'description': '对齐部件',
                'force_parameters': {'precision': 'high'},
                'preconditions': ['hand_near_object'],
                'estimated_time': 4.0
            },
            'insert': {
                'description': '插入部件',
                'force_parameters': {'force': 0.4, 'direction': [0, 0, 1]},
                'preconditions': ['aligned'],
                'estimated_time': 3.0
            }
        }
        
    def create_action(
        self,
        action_type: str,
        target_position: np.ndarray,
        target_orientation: Optional[np.ndarray] = None,
        **kwargs
    ) -> EmbodiedAction:
        template = self._action_templates.get(action_type, {})
        
        action = EmbodiedAction(
            action_id=f"action_{int(time.time())}",
            action_type=action_type,
            target_position=target_position.copy(),
            target_orientation=target_orientation.copy() if target_orientation is not None else np.array([1.0, 0.0, 0.0, 0.0]),
            grip_strength=kwargs.get('grip_strength', template.get('grip_strength', 0.5)),
            approach_direction=np.array(kwargs.get('approach_direction', template.get('approach_direction', [0, 0, 1]))),
            force_parameters=kwargs.get('force_parameters', template.get('force_parameters', {})),
            preconditions=template.get('preconditions', []),
            estimated_time=template.get('estimated_time', 5.0),
            difficulty=kwargs.get('difficulty', 1),
            instructions=kwargs.get('instructions', template.get('description', ''))
        )
        
        return action
        
    def generate_embodied_instructions(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]] = None
    ) -> List[EmbodiedAction]:
        actions = []
        
        if self.llm_session:
            prompt = self._build_embodied_prompt(task_description, context)
            response = self.llm_session.chat_session.chat(prompt)
            
            actions = self._parse_llm_response(response, context)
        else:
            actions = self._generate_rule_based_actions(task_description, context)
            
        return actions
        
    def _build_embodied_prompt(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        prompt_parts = [
            "你是一位具身机器人操作专家。请将以下维修任务分解为具体的具身操作指令。",
            "",
            "每个操作需要包含：",
            "1. 操作类型（抓取、释放、旋转、拉动、推动、拧紧、对齐、插入等）",
            "2. 目标位置坐标",
            "3. 目标方向/朝向",
            "4. 施力大小（扭矩、握力等）",
            "5. 安全注意事项",
            "",
            f"任务描述：{task_description}",
            ""
        ]
        
        if context:
            prompt_parts.append("上下文信息：")
            for key, value in context.items():
                prompt_parts.append(f"  - {key}: {value}")
                
        prompt_parts.append("")
        prompt_parts.append("请以JSON格式输出操作序列，格式如下：")
        prompt_parts.append("""
{
  "actions": [
    {
      "type": "grip",
      "target_position": [x, y, z],
      "grip_strength": 0.6,
      "force_parameters": {"torque": 0.5},
      "instructions": "操作说明"
    }
  ]
}
""")
        
        return "\n".join(prompt_parts)
        
    def _parse_llm_response(
        self,
        response: Tuple[str, Any],
        context: Optional[Dict[str, Any]]
    ) -> List[EmbodiedAction]:
        actions = []
        
        try:
            content = response[0] if isinstance(response, tuple) else str(response)
            
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                data = __import__('json').loads(json_str)
                
                for action_data in data.get('actions', []):
                    action_type = action_data.get('type', 'grip')
                    position = np.array(action_data.get('target_position', [0, 0, 0]))
                    
                    action = self.create_action(
                        action_type=action_type,
                        target_position=position,
                        grip_strength=action_data.get('grip_strength', 0.5),
                        force_parameters=action_data.get('force_parameters', {}),
                        instructions=action_data.get('instructions', '')
                    )
                    actions.append(action)
                    
        except Exception:
            pass
            
        return actions
        
    def _generate_rule_based_actions(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]]
    ) -> List[EmbodiedAction]:
        actions = []
        task_lower = task_description.lower()
        
        target_pos = context.get('target_position', np.array([0.0, 0.5, 1.0])) if context else np.array([0.0, 0.5, 1.0])
        
        if '轴承' in task_lower or '更换' in task_lower or 'bearing' in task_lower:
            actions.append(self.create_action(
                'grip',
                target_pos + np.array([-0.1, 0, 0]),
                grip_strength=0.7,
                instructions='用工具抓取轴承外圈'
            ))
            
            actions.append(self.create_action(
                'pull',
                target_pos,
                force_parameters={'force': 0.8, 'direction': [0, 0, -1]},
                instructions='将旧轴承拉出'
            ))
            
            actions.append(self.create_action(
                'release',
                target_pos + np.array([0, -0.5, 0]),
                instructions='放置旧轴承'
            ))
            
            actions.append(self.create_action(
                'grip',
                target_pos + np.array([0, -0.5, 0]),
                grip_strength=0.6,
                instructions='抓取新轴承'
            ))
            
            actions.append(self.create_action(
                'align',
                target_pos,
                force_parameters={'precision': 'high'},
                instructions='对齐轴承位置'
            ))
            
            actions.append(self.create_action(
                'push',
                target_pos,
                force_parameters={'force': 0.9, 'direction': [0, 0, 1]},
                instructions='压入新轴承'
            ))
            
        elif '螺丝' in task_lower or '拧紧' in task_lower or 'screw' in task_lower:
            actions.append(self.create_action(
                'grip',
                target_pos,
                grip_strength=0.4,
                instructions='抓取螺丝刀'
            ))
            
            actions.append(self.create_action(
                'screw',
                target_pos,
                force_parameters={'torque': 0.7, 'rotation_count': 5},
                instructions='拧紧螺丝'
            ))
            
        else:
            actions.append(self.create_action(
                'grip',
                target_pos,
                grip_strength=0.5,
                instructions='标准抓取操作'
            ))
            
        return actions
        
    def generate_haptic_feedback(
        self,
        action: EmbodiedAction,
        hand_side: HandSide = HandSide.RIGHT
    ):
        if not self.glove:
            return
            
        if action.action_type == 'grip':
            self.glove.set_material_feedback(
                hand_side,
                material_type=1,
                contact_force=action.grip_strength
            )
            
        elif action.action_type == 'release':
            self.glove.play_tap(hand_side)
            
        elif action.action_type == 'screw':
            torque = action.force_parameters.get('torque', 0.5)
            self.glove.set_force_feedback(
                hand_side,
                Finger.INDEX,
                force_normal=torque * 0.3,
                vibration_frequency=80.0,
                vibration_amplitude=torque * 0.5,
                duration=0.2
            )
            
        elif action.action_type == 'pull':
            force = action.force_parameters.get('force', 0.5)
            self.glove.set_force_feedback(
                hand_side,
                None,
                force_normal=force * 0.5,
                vibration_frequency=60.0,
                vibration_amplitude=force * 0.3,
                duration=0.3
            )
            
    def get_action_stats(self) -> Dict[str, Any]:
        return {
            'action_templates': len(self._action_templates),
            'glove_connected': self.glove is not None,
            'llm_available': self.llm_session is not None
        }
