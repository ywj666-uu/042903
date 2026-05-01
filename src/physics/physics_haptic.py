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
    RigidBody,
    BodyType,
    ShapeType,
    CollisionShape,
    MaterialProperties,
    MaterialType,
    ContactPoint,
    PhysicsWorld,
    Joint,
    JointType
)


@dataclass
class PhysicsGloveState:
    finger_body_ids: List[int] = field(default_factory=list)
    
    palm_body_id: int = -1
    
    finger_contact_forces: List[np.ndarray] = field(
        default_factory=lambda: [np.zeros(3) for _ in range(5)]
    )
    
    total_contact_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    contact_normal: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    contact_material: MaterialType = MaterialType.STEEL
    
    is_in_contact: bool = False
    
    contact_depth: float = 0.0
    
    sliding_velocity: float = 0.0


@dataclass
class ContactForceHistory:
    normal_forces: deque = field(default_factory=lambda: deque(maxlen=100))
    friction_forces: deque = field(default_factory=lambda: deque(maxlen=100))
    timestamps: deque = field(default_factory=lambda: deque(maxlen=100))
    
    def add_sample(self, normal: float, friction: float):
        self.normal_forces.append(normal)
        self.friction_forces.append(friction)
        self.timestamps.append(time.time())
        
    def get_average_normal(self) -> float:
        if not self.normal_forces:
            return 0.0
        return sum(self.normal_forces) / len(self.normal_forces)
        
    def get_peak_normal(self) -> float:
        if not self.normal_forces:
            return 0.0
        return max(self.normal_forces)


class PhysicsGloveInterface:
    FINGER_RADIUS = 0.01
    FINGER_LENGTH = 0.08
    
    PALM_SIZE = np.array([0.08, 0.02, 0.12])
    
    STIFFNESS_THRESHOLD = 0.5
    FRICTION_THRESHOLD = 0.3
    
    def __init__(
        self,
        physics_world: PhysicsWorld,
        use_simulation: bool = True
    ):
        self.physics_world = physics_world
        self.use_simulation = use_simulation
        
        self.left_hand_state = HandState(hand_side=HandSide.LEFT)
        self.right_hand_state = HandState(hand_side=HandSide.RIGHT)
        
        self.left_physics_state = PhysicsGloveState()
        self.right_physics_state = PhysicsGloveState()
        
        self._command_queue: deque = deque(maxlen=100)
        self._active_commands: List[ForceFeedbackCommand] = []
        
        self._hand_history: deque = deque(maxlen=100)
        
        self._grip_threshold = 0.3
        self._release_threshold = 0.1
        
        self._is_gripping: bool = False
        self._grip_start_time: float = 0.0
        
        self._last_update_time: float = time.time()
        
        self._contact_history_left = ContactForceHistory()
        self._contact_history_right = ContactForceHistory()
        
        self._gripped_body_id: Optional[int] = None
        self._grip_joint_id: Optional[int] = None
        
        self._force_gain: float = 0.1
        self._torque_gain: float = 0.05
        
        self._vibration_damping: float = 0.8
        self._stiffness_multiplier: float = 1.0
        
        self._create_glove_physics_bodies()
        
    def _create_glove_physics_bodies(self):
        finger_material = MaterialProperties(
            density=1000.0,
            restitution=0.1,
            static_friction=0.8,
            dynamic_friction=0.5
        )
        
        for hand_side, state in [
            (HandSide.LEFT, self.left_physics_state),
            (HandSide.RIGHT, self.right_physics_state)
        ]:
            offset = -0.5 if hand_side == HandSide.LEFT else 0.5
            
            for i in range(5):
                finger_name = f"glove_{hand_side.value}_finger_{i}"
                
                base_pos = np.array([offset + i * 0.02, 0.0, 0.5])
                
                finger_body = self.physics_world.create_sphere(
                    name=finger_name,
                    radius=self.FINGER_RADIUS,
                    position=base_pos,
                    body_type=BodyType.KINEMATIC,
                    material=finger_material
                )
                
                state.finger_body_ids.append(finger_body.body_id)
                
            palm_name = f"glove_{hand_side.value}_palm"
            palm_pos = np.array([offset, 0.0, 0.5])
            
            palm_body = self.physics_world.create_box(
                name=palm_name,
                half_extents=self.PALM_SIZE / 2.0,
                position=palm_pos,
                body_type=BodyType.KINEMATIC,
                material=finger_material
            )
            
            state.palm_body_id = palm_body.body_id
            
    def get_hand_state(self, hand_side: HandSide) -> HandState:
        if hand_side == HandSide.LEFT:
            return self.left_hand_state
        else:
            return self.right_hand_state
            
    def get_physics_state(self, hand_side: HandSide) -> PhysicsGloveState:
        if hand_side == HandSide.LEFT:
            return self.left_physics_state
        else:
            return self.right_physics_state
            
    def set_hand_pose(
        self,
        hand_side: HandSide,
        wrist_position: np.ndarray,
        wrist_rotation: np.ndarray,
        finger_flexions: Optional[List[float]] = None
    ):
        hand = self.get_hand_state(hand_side)
        physics_state = self.get_physics_state(hand_side)
        
        hand.wrist_position = wrist_position.copy()
        hand.wrist_rotation = wrist_rotation.copy()
        hand.timestamp = time.time()
        
        if finger_flexions is not None:
            for i, flexion in enumerate(finger_flexions):
                if i < len(hand.fingers):
                    hand.fingers[i].flexion = np.clip(flexion, 0.0, 1.0)
                    
        self._update_physics_bodies_from_pose(hand_side)
        
        self._hand_history.append({
            'timestamp': time.time(),
            'hand_side': hand_side,
            'wrist_position': wrist_position.copy(),
            'wrist_rotation': wrist_rotation.copy()
        })
        
    def _update_physics_bodies_from_pose(self, hand_side: HandSide):
        hand = self.get_hand_state(hand_side)
        physics_state = self.get_physics_state(hand_side)
        
        hand_center = hand.wrist_position.copy()
        
        palm_body = self.physics_world.get_body(physics_state.palm_body_id)
        if palm_body:
            palm_offset = np.array([0.0, 0.0, 0.05])
            palm_body.position = hand_center + palm_offset
            
            roll, pitch, yaw = hand.wrist_rotation
            palm_body.rotation = self._euler_to_rotation(roll, pitch, yaw)
            
        for i, (body_id, finger) in enumerate(zip(
            physics_state.finger_body_ids,
            hand.fingers
        )):
            finger_body = self.physics_world.get_body(body_id)
            if finger_body:
                finger_offset = self._calculate_finger_position(
                    hand_center,
                    i,
                    finger.flexion
                )
                finger_body.position = finger_offset
                
    def _calculate_finger_position(
        self,
        base_position: np.ndarray,
        finger_index: int,
        flexion: float
    ) -> np.ndarray:
        finger_spacing = np.array([0.02, 0.0, 0.0])
        finger_extension = np.array([0.0, 0.0, self.FINGER_LENGTH * (1 - flexion)])
        
        base_offset = (finger_index - 2) * finger_spacing
        
        return base_position + base_offset + finger_extension
        
    def _euler_to_rotation(
        self,
        roll: float,
        pitch: float,
        yaw: float
    ) -> np.ndarray:
        cx, sx = np.cos(roll), np.sin(roll)
        cy, sy = np.cos(pitch), np.sin(pitch)
        cz, sz = np.cos(yaw), np.sin(yaw)
        
        return np.array([
            [cy * cz, -cy * sz, sy],
            [sx * sy * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy],
            [-cx * sy * cz + sx * sz, cx * sy * sz + sx * cz, cx * cy]
        ])
        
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
                
        self._update_contact_forces_from_physics()
        
        self._check_grip_force_feedback()
        
        if self.use_simulation:
            self._simulate_gesture_recognition()
            
    def _update_contact_forces_from_physics(self):
        for hand_side, state, history in [
            (HandSide.LEFT, self.left_physics_state, self._contact_history_left),
            (HandSide.RIGHT, self.right_physics_state, self._contact_history_right)
        ]:
            hand = self.get_hand_state(hand_side)
            
            total_normal_force = 0.0
            total_friction_force = np.zeros(3)
            in_contact = False
            contact_depth = 0.0
            contact_normal = np.zeros(3)
            contact_material = MaterialType.STEEL
            
            for i, body_id in enumerate(state.finger_body_ids):
                contacts = self.physics_world.get_body_contacts(body_id)
                
                finger_normal = 0.0
                finger_friction = np.zeros(3)
                finger_contact = False
                
                for contact in contacts:
                    normal_force = contact.normal_force
                    friction_force = contact.friction_force
                    
                    if contact.body_b == body_id:
                        effective_normal = -contact.normal
                    else:
                        effective_normal = contact.normal
                        
                    finger_normal += normal_force
                    finger_friction += friction_force
                    finger_contact = True
                    contact_depth = max(contact_depth, contact.penetration)
                    contact_normal = effective_normal
                    
                    other_body = self.physics_world.get_body(
                        contact.body_a if contact.body_b == body_id else contact.body_b
                    )
                    if other_body and other_body.shapes:
                        mat_props = other_body.shapes[0].material
                        if mat_props.static_friction > 0.7:
                            contact_material = MaterialType.RUBBER
                        elif mat_props.density > 7000:
                            contact_material = MaterialType.STEEL
                            
                hand.fingers[i].force_normal = finger_normal * self._force_gain
                hand.fingers[i].force_tangential = np.linalg.norm(finger_friction) * self._force_gain
                hand.fingers[i].is_touching = finger_contact
                
                if finger_contact:
                    total_normal_force += finger_normal
                    total_friction_force += finger_friction
                    in_contact = True
                    
            palm_contacts = self.physics_world.get_body_contacts(state.palm_body_id)
            for contact in palm_contacts:
                normal_force = contact.normal_force
                total_normal_force += normal_force
                in_contact = True
                contact_depth = max(contact_depth, contact.penetration)
                
            state.is_in_contact = in_contact
            state.total_contact_force = contact_normal * total_normal_force + total_friction_force
            state.contact_depth = contact_depth
            state.contact_normal = contact_normal
            state.contact_material = contact_material
            
            hand.palm_force = total_normal_force * self._force_gain * 0.5
            hand.grip_strength = hand.calculate_grip_force()
            
            if in_contact:
                history.add_sample(
                    total_normal_force,
                    np.linalg.norm(total_friction_force)
                )
                
            self._render_haptic_feedback(hand_side)
            
    def _render_haptic_feedback(self, hand_side: HandSide):
        state = self.get_physics_state(hand_side)
        hand = self.get_hand_state(hand_side)
        
        if not state.is_in_contact:
            for finger in hand.fingers:
                finger.vibration_frequency = 0.0
                finger.vibration_amplitude = 0.0
            return
            
        total_force = np.linalg.norm(state.total_contact_force)
        
        contact_stiffness = 0.5
        if state.contact_material == MaterialType.RUBBER:
            contact_stiffness = 0.2
        elif state.contact_material == MaterialType.STEEL:
            contact_stiffness = 0.9
            
        vibration_freq = 50.0 + total_force * 100.0 * (1 - self._vibration_damping)
        vibration_freq *= self._stiffness_multiplier * contact_stiffness
        
        vibration_amp = min(total_force * 0.1 * self._force_gain, 1.0)
        
        for finger in hand.fingers:
            if finger.is_touching:
                finger.vibration_frequency = vibration_freq
                finger.vibration_amplitude = vibration_amp
                
                if state.sliding_velocity > 0.01:
                    finger.vibration_frequency *= 1.5
                    
    def _check_grip_force_feedback(self):
        if not self._is_gripping or self._gripped_body_id is None:
            return
            
        gripped_body = self.physics_world.get_body(self._gripped_body_id)
        if not gripped_body:
            return
            
        mass_effect = gripped_body.mass * 0.1
        gravity_effect = np.abs(self.physics_world.gravity[1]) * 0.01
        
        for hand_side in [HandSide.LEFT, HandSide.RIGHT]:
            hand = self.get_hand_state(hand_side)
            for finger in hand.fingers:
                if finger.is_touching:
                    finger.force_normal += mass_effect + gravity_effect
                    
    def detect_grip_event(self, hand_side: HandSide) -> Tuple[bool, bool]:
        hand = self.get_hand_state(hand_side)
        state = self.get_physics_state(hand_side)
        
        physical_grip_force = hand.grip_strength
        contact_present = state.is_in_contact
        
        effective_threshold = self._grip_threshold
        if contact_present:
            effective_threshold *= 0.8
            
        is_gripping_now = physical_grip_force > effective_threshold and contact_present
        was_gripping = self._is_gripping
        
        grip_started = is_gripping_now and not was_gripping
        grip_released = not is_gripping_now and was_gripping
        
        if grip_started:
            self._is_gripping = True
            self._grip_start_time = time.time()
            self._try_create_grip_joint(hand_side)
            
        if grip_released:
            self._is_gripping = False
            self._release_grip_joint()
            
        return grip_started, grip_released
        
    def _try_create_grip_joint(self, hand_side: HandSide):
        state = self.get_physics_state(hand_side)
        
        for body_id in state.finger_body_ids + [state.palm_body_id]:
            contacts = self.physics_world.get_body_contacts(body_id)
            
            for contact in contacts:
                other_body_id = contact.body_b if contact.body_a == body_id else contact.body_a
                
                other_body = self.physics_world.get_body(other_body_id)
                if other_body and other_body.body_type == BodyType.DYNAMIC:
                    joint = self.physics_world.create_joint(
                        JointType.FIXED,
                        state.palm_body_id,
                        other_body_id,
                        contact.position
                    )
                    
                    self._gripped_body_id = other_body_id
                    self._grip_joint_id = joint.joint_id
                    
                    print(f"[物理手套] 创建握持关节: body_id={other_body_id}")
                    return
                    
    def _release_grip_joint(self):
        if self._grip_joint_id is not None:
            self.physics_world.remove_joint(self._grip_joint_id)
            self._grip_joint_id = None
            print(f"[物理手套] 释放握持关节")
            
        self._gripped_body_id = None
        
    def get_grip_duration(self) -> float:
        if self._is_gripping:
            return time.time() - self._grip_start_time
        return 0.0
        
    def set_force_gain(self, gain: float):
        self._force_gain = max(0.01, min(10.0, gain))
        
    def set_torque_gain(self, gain: float):
        self._torque_gain = max(0.01, min(2.0, gain))
        
    def set_stiffness_multiplier(self, multiplier: float):
        self._stiffness_multiplier = max(0.1, min(5.0, multiplier))
        
    def set_vibration_damping(self, damping: float):
        self._vibration_damping = max(0.0, min(1.0, damping))
        
    def get_contact_history(self, hand_side: HandSide) -> ContactForceHistory:
        if hand_side == HandSide.LEFT:
            return self._contact_history_left
        else:
            return self._contact_history_right
            
    def calculate_environment_reaction_force(
        self,
        hand_side: HandSide,
        target_force: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        state = self.get_physics_state(hand_side)
        
        if not state.is_in_contact:
            return np.zeros(3), 1.0
            
        normal_component = np.dot(target_force, state.contact_normal) * state.contact_normal
        tangent_component = target_force - normal_component
        
        material = state.contact_material
        
        material_props = MaterialProperties.from_type(material)
        
        max_friction = normal_component * material_props.dynamic_friction
        tangent_mag = np.linalg.norm(tangent_component)
        
        if tangent_mag > max_friction:
            effective_tangent = tangent_component * (max_friction / tangent_mag)
            slip_ratio = tangent_mag / max_friction
        else:
            effective_tangent = tangent_component
            slip_ratio = 1.0
            
        effective_stiffness = 1.0
        if material == MaterialType.RUBBER:
            effective_stiffness = 0.3
        elif material == MaterialType.STEEL:
            effective_stiffness = 0.95
            
        effective_normal = normal_component * effective_stiffness
        effective_force = effective_normal + effective_tangent
        
        return effective_force, slip_ratio
        
    def get_statistics(self) -> Dict[str, Any]:
        return {
            'left_hand_grip': self.left_hand_state.grip_strength,
            'right_hand_grip': self.right_hand_state.grip_strength,
            'left_contact': self.left_physics_state.is_in_contact,
            'right_contact': self.right_physics_state.is_in_contact,
            'is_gripping': self._is_gripping,
            'gripped_body': self._gripped_body_id,
            'grip_duration': self.get_grip_duration(),
            'left_contact_depth': self.left_physics_state.contact_depth,
            'right_contact_depth': self.right_physics_state.contact_depth,
            'force_gain': self._force_gain,
            'torque_gain': self._torque_gain
        }
        
    def reset(self):
        self.left_hand_state = HandState(hand_side=HandSide.LEFT)
        self.right_hand_state = HandState(hand_side=HandSide.RIGHT)
        
        self.left_physics_state = PhysicsGloveState()
        self.right_physics_state = PhysicsGloveState()
        
        self._command_queue.clear()
        self._active_commands.clear()
        self._hand_history.clear()
        
        self._is_gripping = False
        self._grip_start_time = 0.0
        
        self._release_grip_joint()
        
        self._contact_history_left = ContactForceHistory()
        self._contact_history_right = ContactForceHistory()
