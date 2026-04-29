import time
import threading
import json
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field, asdict
from collections import deque
import numpy as np
import cv2

from .events import (
    GestureTemplate,
    EquipmentStatus,
    IndustrialEventType
)
from ..hand_tracking import HandDetector, HandInfo, HandLandmark
from ..gesture import GestureRecognizer, GestureResult
from ..physics import Vector2D, Vector3D
from ..events import get_event_bus


@dataclass
class CapturedGesture:
    gesture_id: str = ""
    name: str = ""
    timestamp: float = field(default_factory=time.time)
    duration: float = 0.0
    
    hand_landmarks_sequence: List[Dict[str, Any]] = field(default_factory=list)
    palm_positions: List[Tuple[float, float, float]] = field(default_factory=list)
    finger_angles: List[Dict[str, float]] = field(default_factory=list)
    hand_velocities: List[Tuple[float, float, float]] = field(default_factory=list)
    
    confidence: float = 0.0
    matched_template: Optional[str] = None
    similarity_score: float = 0.0
    
    is_recording: bool = False
    start_frame: int = 0
    end_frame: int = 0


@dataclass
class HolographicGuide:
    guide_id: str = ""
    name: str = ""
    description: str = ""
    template_id: str = ""
    
    hologram_points: List[Dict[str, Any]] = field(default_factory=list)
    animation_frames: List[Dict[str, Any]] = field(default_factory=list)
    key_frames: List[int] = field(default_factory=list)
    
    step_instructions: List[str] = field(default_factory=list)
    safety_notes: List[str] = field(default_factory=list)
    tips: List[str] = field(default_factory=list)
    
    author: str = ""
    difficulty: int = 1
    estimated_time: float = 0.0
    created_at: float = field(default_factory=time.time)
    
    is_active: bool = False
    current_step: int = 0
    animation_frame: int = 0


@dataclass
class RemoteInstruction:
    instruction_id: str = ""
    from_technician: str = ""
    to_technician: str = ""
    
    instruction_type: str = ""
    content: str = ""
    timestamp: float = field(default_factory=time.time)
    
    hand_guidance: Optional[Dict[str, Any]] = None
    arrow_guidance: List[Dict[str, Any]] = field(default_factory=list)
    highlight_regions: List[Dict[str, Any]] = field(default_factory=list)
    
    is_acknowledged: bool = False
    acknowledged_at: Optional[float] = None


class GestureMatcher:
    SIMILARITY_THRESHOLD = 0.7
    
    def __init__(self):
        self._templates: Dict[str, GestureTemplate] = {}
        
    def add_template(self, template: GestureTemplate):
        self._templates[template.gesture_id] = template
        
    def remove_template(self, template_id: str):
        if template_id in self._templates:
            del self._templates[template_id]
            
    def get_template(self, template_id: str) -> Optional[GestureTemplate]:
        return self._templates.get(template_id)
        
    def get_all_templates(self) -> List[GestureTemplate]:
        return list(self._templates.values())
        
    def match(
        self,
        captured_gesture: CapturedGesture
    ) -> Tuple[Optional[str], float]:
        if not self._templates:
            return None, 0.0
            
        best_match = None
        best_score = 0.0
        
        for template_id, template in self._templates.items():
            score = self._calculate_similarity(captured_gesture, template)
            
            if score > best_score:
                best_score = score
                best_match = template_id
                
        if best_score >= self.SIMILARITY_THRESHOLD:
            return best_match, best_score
            
        return None, best_score
        
    def _calculate_similarity(
        self,
        captured: CapturedGesture,
        template: GestureTemplate
    ) -> float:
        if not captured.palm_positions or not template.hand_positions:
            return 0.0
            
        scores = []
        
        palm_score = self._calculate_position_similarity(
            captured.palm_positions,
            template.hand_positions
        )
        scores.append(palm_score * 0.4)
        
        if captured.finger_angles and template.finger_angles:
            finger_score = self._calculate_finger_similarity(
                captured.finger_angles,
                template.finger_angles
            )
            scores.append(finger_score * 0.35)
            
        if captured.hand_landmarks_sequence and template.landmarks_sequence:
            landmark_score = self._calculate_landmark_similarity(
                captured.hand_landmarks_sequence,
                template.landmarks_sequence
            )
            scores.append(landmark_score * 0.25)
            
        return sum(scores) if scores else 0.0
        
    def _calculate_position_similarity(
        self,
        positions1: List[Tuple[float, float, float]],
        positions2: List[Tuple[float, float, float]]
    ) -> float:
        if not positions1 or not positions2:
            return 0.0
            
        min_len = min(len(positions1), len(positions2))
        if min_len < 3:
            return 0.0
            
        step1 = len(positions1) // min(min_len, 10)
        step2 = len(positions2) // min(min_len, 10)
        
        sampled1 = positions1[::step1][:10]
        sampled2 = positions2[::step2][:10]
        
        min_len2 = min(len(sampled1), len(sampled2))
        if min_len2 < 3:
            return 0.0
            
        distances = []
        for i in range(min_len2):
            p1 = sampled1[i]
            p2 = sampled2[i]
            
            dist = np.sqrt(
                (p1[0] - p2[0]) ** 2 +
                (p1[1] - p2[1]) ** 2 +
                (p1[2] - p2[2]) ** 2
            )
            distances.append(dist)
            
        avg_distance = np.mean(distances)
        
        max_expected_distance = 0.5
        similarity = max(0.0, 1.0 - avg_distance / max_expected_distance)
        
        return similarity
        
    def _calculate_finger_similarity(
        self,
        angles1: List[Dict[str, float]],
        angles2: List[Dict[str, float]]
    ) -> float:
        if not angles1 or not angles2:
            return 0.0
            
        min_len = min(len(angles1), len(angles2))
        if min_len < 3:
            return 0.0
            
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        
        total_similarity = 0.0
        count = 0
        
        for i in range(min_len):
            for finger in finger_names:
                angle1 = angles1[i].get(finger, 0.0)
                angle2 = angles2[i].get(finger, 0.0)
                
                angle_diff = abs(angle1 - angle2)
                finger_similarity = max(0.0, 1.0 - angle_diff / 180.0)
                
                total_similarity += finger_similarity
                count += 1
                
        return total_similarity / count if count > 0 else 0.0
        
    def _calculate_landmark_similarity(
        self,
        landmarks1: List[Dict[str, Any]],
        landmarks2: List[Dict[str, Any]]
    ) -> float:
        if not landmarks1 or not landmarks2:
            return 0.0
            
        min_len = min(len(landmarks1), len(landmarks2))
        if min_len < 3:
            return 0.0
            
        step1 = len(landmarks1) // min(min_len, 5)
        step2 = len(landmarks2) // min(min_len, 5)
        
        sampled1 = landmarks1[::step1][:5]
        sampled2 = landmarks2[::step2][:5]
        
        min_len2 = min(len(sampled1), len(sampled2))
        if min_len2 < 2:
            return 0.0
            
        total_similarity = 0.0
        
        for i in range(min_len2):
            frame1 = sampled1[i]
            frame2 = sampled2[i]
            
            if 'landmarks' not in frame1 or 'landmarks' not in frame2:
                continue
                
            lm1 = frame1['landmarks']
            lm2 = frame2['landmarks']
            
            if len(lm1) != len(lm2):
                continue
                
            frame_distances = []
            for j in range(len(lm1)):
                p1 = lm1[j]
                p2 = lm2[j]
                
                dist = np.sqrt(
                    (p1.get('x', 0) - p2.get('x', 0)) ** 2 +
                    (p1.get('y', 0) - p2.get('y', 0)) ** 2 +
                    (p1.get('z', 0) - p2.get('z', 0)) ** 2
                )
                frame_distances.append(dist)
                
            avg_frame_dist = np.mean(frame_distances)
            frame_similarity = max(0.0, 1.0 - avg_frame_dist * 2.0)
            
            total_similarity += frame_similarity
            
        return total_similarity / min_len2 if min_len2 > 0 else 0.0


class GestureRecorder:
    def __init__(
        self,
        hand_detector: Optional[HandDetector] = None
    ):
        self.hand_detector = hand_detector if hand_detector else HandDetector()
        
        self._is_recording = False
        self._current_gesture: Optional[CapturedGesture] = None
        self._frame_count = 0
        
        self._last_palm_position: Optional[Tuple[float, float, float]] = None
        
    def start_recording(self, name: str = "", gesture_id: str = "") -> bool:
        if self._is_recording:
            return False
            
        if not gesture_id:
            gesture_id = f"gesture_{int(time.time())}"
            
        self._current_gesture = CapturedGesture(
            gesture_id=gesture_id,
            name=name,
            is_recording=True,
            start_frame=self._frame_count
        )
        
        self._is_recording = True
        self._last_palm_position = None
        
        print(f"开始录制手势: {name or gesture_id}")
        return True
        
    def process_frame(
        self,
        frame: np.ndarray
    ) -> Tuple[np.ndarray, bool]:
        display = frame.copy()
        
        hands_info = self.hand_detector.detect(frame)
        
        if self._is_recording and self._current_gesture:
            if hands_info:
                hand = hands_info[0]
                
                landmarks_data = []
                for i, lm in enumerate(hand.landmarks):
                    landmarks_data.append({
                        'index': i,
                        'x': lm.x,
                        'y': lm.y,
                        'z': lm.z,
                        'visibility': lm.visibility
                    })
                    
                self._current_gesture.hand_landmarks_sequence.append({
                    'landmarks': landmarks_data,
                    'timestamp': time.time()
                })
                
                palm_center = HandDetector.get_palm_center(hand)
                wrist = hand.landmarks[0]
                palm_3d = (palm_center.x, palm_center.y, wrist.z)
                
                self._current_gesture.palm_positions.append(palm_3d)
                
                finger_angles = self._calculate_finger_angles(hand)
                self._current_gesture.finger_angles.append(finger_angles)
                
                if self._last_palm_position is not None:
                    velocity = (
                        palm_3d[0] - self._last_palm_position[0],
                        palm_3d[1] - self._last_palm_position[1],
                        palm_3d[2] - self._last_palm_position[2]
                    )
                    self._current_gesture.hand_velocities.append(velocity)
                    
                self._last_palm_position = palm_3d
                
            h, w = display.shape[:2]
            cv2.rectangle(display, (10, 10), (w-10, 50), (0, 0, 255), -1)
            cv2.putText(
                display,
                f"录制中... 帧: {len(self._current_gesture.palm_positions)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
            
        display = self.hand_detector.draw_landmarks(display, hands_info)
        
        self._frame_count += 1
        
        return display, self._is_recording
        
    def _calculate_finger_angles(self, hand: HandInfo) -> Dict[str, float]:
        fingers = {
            'thumb': [1, 2, 3, 4],
            'index': [5, 6, 7, 8],
            'middle': [9, 10, 11, 12],
            'ring': [13, 14, 15, 16],
            'pinky': [17, 18, 19, 20]
        }
        
        angles = {}
        
        for finger_name, indices in fingers.items():
            if len(indices) >= 3:
                p1 = hand.landmarks[indices[0]]
                p2 = hand.landmarks[indices[1]]
                p3 = hand.landmarks[indices[2]]
                
                v1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
                v2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
                
                v1_norm = np.linalg.norm(v1)
                v2_norm = np.linalg.norm(v2)
                
                if v1_norm > 0 and v2_norm > 0:
                    cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
                    cos_angle = max(-1.0, min(1.0, cos_angle))
                    angle = np.degrees(np.arccos(cos_angle))
                    angles[finger_name] = float(angle)
                else:
                    angles[finger_name] = 180.0
            else:
                angles[finger_name] = 180.0
                
        return angles
        
    def stop_recording(self) -> Optional[CapturedGesture]:
        if not self._is_recording or not self._current_gesture:
            return None
            
        self._current_gesture.is_recording = False
        self._current_gesture.end_frame = self._frame_count
        self._current_gesture.duration = len(self._current_gesture.palm_positions) * 0.033
        
        recorded_gesture = self._current_gesture
        self._current_gesture = None
        self._is_recording = False
        
        print(f"手势录制完成: {recorded_gesture.name}")
        print(f"   - 帧数: {len(recorded_gesture.palm_positions)}")
        print(f"   - 时长: {recorded_gesture.duration:.2f}秒")
        
        return recorded_gesture
        
    def is_recording(self) -> bool:
        return self._is_recording


class HolographicRenderer:
    def __init__(self):
        self._guides: Dict[str, HolographicGuide] = {}
        self._active_guide: Optional[HolographicGuide] = None
        
    def create_guide_from_template(
        self,
        template: GestureTemplate,
        name: str = "",
        description: str = ""
    ) -> HolographicGuide:
        guide = HolographicGuide(
            guide_id=f"guide_{int(time.time())}",
            name=name or f"Guide for {template.name}",
            description=description or template.description,
            template_id=template.gesture_id,
            step_instructions=template.instructions,
            safety_notes=template.safety_notes,
            author=template.author_id,
            difficulty=template.difficulty
        )
        
        self._guides[guide.guide_id] = guide
        
        if template.landmarks_sequence:
            for i, frame_data in enumerate(template.landmarks_sequence):
                if 'landmarks' in frame_data:
                    guide.hologram_points.append({
                        'frame': i,
                        'landmarks': frame_data['landmarks']
                    })
                    
        guide.animation_frames = self._generate_animation_frames(template)
        
        return guide
        
    def _generate_animation_frames(
        self,
        template: GestureTemplate
    ) -> List[Dict[str, Any]]:
        frames = []
        
        if template.hand_positions:
            n = len(template.hand_positions)
            key_interval = max(1, n // 10)
            
            for i in range(0, n, key_interval):
                pos = template.hand_positions[i]
                frame = {
                    'frame_index': i,
                    'position': pos,
                    'angles': template.finger_angles[i] if i < len(template.finger_angles) else {}
                }
                frames.append(frame)
                
        return frames
        
    def start_guide(self, guide_id: str) -> bool:
        if guide_id not in self._guides:
            return False
            
        self._active_guide = self._guides[guide_id]
        self._active_guide.is_active = True
        self._active_guide.current_step = 0
        self._active_guide.animation_frame = 0
        
        print(f"开始全息指引: {self._active_guide.name}")
        return True
        
    def stop_guide(self):
        if self._active_guide:
            self._active_guide.is_active = False
            self._active_guide = None
            print("停止全息指引")
            
    def next_step(self) -> bool:
        if not self._active_guide:
            return False
            
        if self._active_guide.current_step < len(self._active_guide.step_instructions) - 1:
            self._active_guide.current_step += 1
            return True
        return False
        
    def previous_step(self) -> bool:
        if not self._active_guide:
            return False
            
        if self._active_guide.current_step > 0:
            self._active_guide.current_step -= 1
            return True
        return False
        
    def draw_overlay(
        self,
        frame: np.ndarray,
        draw_hand_ghost: bool = True,
        draw_arrows: bool = True,
        draw_instructions: bool = True
    ) -> np.ndarray:
        display = frame.copy()
        
        if not self._active_guide:
            return display
            
        h, w = frame.shape[:2]
        
        if self._active_guide.animation_frames:
            self._active_guide.animation_frame = (
                self._active_guide.animation_frame + 1
            ) % (len(self._active_guide.animation_frames) * 10)
            
            frame_idx = self._active_guide.animation_frame // 10
            if frame_idx < len(self._active_guide.animation_frames):
                anim_frame = self._active_guide.animation_frames[frame_idx]
                
                if draw_hand_ghost:
                    ghost_x = int(anim_frame['position'][0] * w * 0.5 + w * 0.25)
                    ghost_y = int(anim_frame['position'][1] * h * 0.5 + h * 0.25)
                    
                    ghost_color = (100, 200, 255)
                    
                    hand_size = 80
                    cv2.ellipse(
                        display,
                        (ghost_x, ghost_y),
                        (hand_size // 2, hand_size // 2),
                        0, 0, 360,
                        ghost_color,
                        2,
                        cv2.LINE_AA
                    )
                    
                    overlay = display.copy()
                    cv2.ellipse(
                        overlay,
                        (ghost_x, ghost_y),
                        (hand_size // 2, hand_size // 2),
                        0, 0, 360,
                        ghost_color,
                        -1
                    )
                    cv2.addWeighted(overlay, 0.2, display, 0.8, 0, display)
                    
                    finger_colors = [
                        (255, 100, 100),
                        (100, 255, 100),
                        (100, 100, 255),
                        (255, 255, 100),
                        (255, 100, 255)
                    ]
                    
                    finger_angles = anim_frame.get('angles', {})
                    for i, (finger, angle) in enumerate(finger_angles.items()):
                        finger_color = finger_colors[i % len(finger_colors)]
                        
                        angle_ratio = angle / 180.0
                        finger_length = int(20 + 40 * angle_ratio)
                        
                        start_angle = i * 72 - 144
                        end_angle = start_angle + int(72 * angle_ratio)
                        
                        cv2.ellipse(
                            display,
                            (ghost_x, ghost_y),
                            (hand_size // 2 + 10, hand_size // 2 + 10),
                            0,
                            start_angle,
                            end_angle,
                            finger_color,
                            3
                        )
                        
        if draw_instructions and self._active_guide.step_instructions:
            current_step = self._active_guide.current_step
            total_steps = len(self._active_guide.step_instructions)
            
            instruction = self._active_guide.step_instructions[current_step]
            
            cv2.rectangle(display, (10, h - 80), (w - 10, h - 10), (0, 0, 0), -1)
            overlay = display.copy()
            cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
            
            step_text = f"步骤 {current_step + 1}/{total_steps}"
            cv2.putText(
                display,
                step_text,
                (20, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )
            
            cv2.putText(
                display,
                instruction,
                (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            if self._active_guide.safety_notes:
                safety_text = f"⚠️ {self._active_guide.safety_notes[0]}"
                cv2.putText(
                    display,
                    safety_text,
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 100, 255),
                    1
                )
                
        return display
        
    def get_active_guide(self) -> Optional[HolographicGuide]:
        return self._active_guide
        
    def get_all_guides(self) -> List[HolographicGuide]:
        return list(self._guides.values())


class RemoteInstructor:
    def __init__(self):
        self._instructions: deque = deque(maxlen=50)
        self._sent_instructions: deque = deque(maxlen=50)
        
        self._is_instructor_mode = False
        self._is_student_mode = False
        
        self._pending_guidelines: List[Dict[str, Any]] = []
        
    def set_mode(self, mode: str):
        if mode == 'instructor':
            self._is_instructor_mode = True
            self._is_student_mode = False
            print("切换到技师模式（远程指导）")
        elif mode == 'student':
            self._is_instructor_mode = False
            self._is_student_mode = True
            print("切换到学员模式（接收指导）")
        else:
            self._is_instructor_mode = False
            self._is_student_mode = False
            
    def send_instruction(
        self,
        content: str,
        instruction_type: str = "text",
        from_technician: str = "技师",
        hand_guidance: Optional[Dict[str, Any]] = None,
        arrow_guidance: List[Dict[str, Any]] = None,
        highlight_regions: List[Dict[str, Any]] = None
    ) -> RemoteInstruction:
        instruction = RemoteInstruction(
            instruction_id=f"inst_{int(time.time())}",
            from_technician=from_technician,
            instruction_type=instruction_type,
            content=content,
            hand_guidance=hand_guidance,
            arrow_guidance=arrow_guidance or [],
            highlight_regions=highlight_regions or []
        )
        
        self._sent_instructions.append(instruction)
        self._instructions.append(instruction)
        
        print(f"发送指导指令: {content}")
        
        return instruction
        
    def receive_instruction(self, instruction: RemoteInstruction):
        self._instructions.append(instruction)
        print(f"收到指导: {instruction.content}")
        
    def get_pending_instructions(self) -> List[RemoteInstruction]:
        return [i for i in self._instructions if not i.is_acknowledged]
        
    def acknowledge_instruction(self, instruction_id: str) -> bool:
        for inst in self._instructions:
            if inst.instruction_id == instruction_id:
                inst.is_acknowledged = True
                inst.acknowledged_at = time.time()
                print(f"确认收到指令: {inst.content}")
                return True
        return False
        
    def add_arrow_guidance(
        self,
        start_point: Tuple[float, float],
        end_point: Tuple[float, float],
        color: Tuple[int, int, int] = (0, 255, 0),
        label: str = ""
    ):
        self._pending_guidelines.append({
            'type': 'arrow',
            'start': start_point,
            'end': end_point,
            'color': color,
            'label': label,
            'timestamp': time.time()
        })
        
    def add_highlight(
        self,
        x: float,
        y: float,
        radius: float,
        color: Tuple[int, int, int] = (0, 0, 255),
        label: str = ""
    ):
        self._pending_guidelines.append({
            'type': 'highlight',
            'x': x,
            'y': y,
            'radius': radius,
            'color': color,
            'label': label,
            'timestamp': time.time()
        })
        
    def draw_remote_overlay(self, frame: np.ndarray) -> np.ndarray:
        display = frame.copy()
        h, w = frame.shape[:2]
        
        for guideline in self._pending_guidelines:
            if guideline['type'] == 'arrow':
                start_px = (int(guideline['start'][0] * w), int(guideline['start'][1] * h))
                end_px = (int(guideline['end'][0] * w), int(guideline['end'][1] * h))
                
                cv2.arrowedLine(
                    display,
                    start_px,
                    end_px,
                    guideline['color'],
                    3,
                    tipLength=0.2
                )
                
                if guideline['label']:
                    mid_px = (
                        (start_px[0] + end_px[0]) // 2,
                        (start_px[1] + end_px[1]) // 2
                    )
                    cv2.putText(
                        display,
                        guideline['label'],
                        mid_px,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        guideline['color'],
                        2
                    )
                    
            elif guideline['type'] == 'highlight':
                cx = int(guideline['x'] * w)
                cy = int(guideline['y'] * h)
                radius = int(guideline['radius'] * min(w, h))
                
                cv2.circle(display, (cx, cy), radius, guideline['color'], 3)
                
                overlay = display.copy()
                cv2.circle(overlay, (cx, cy), radius, guideline['color'], -1)
                cv2.addWeighted(overlay, 0.3, display, 0.7, 0, display)
                
                if guideline['label']:
                    cv2.putText(
                        display,
                        guideline['label'],
                        (cx - 30, cy - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        guideline['color'],
                        2
                    )
                    
        current_time = time.time()
        self._pending_guidelines = [
            g for g in self._pending_guidelines
            if current_time - g['timestamp'] < 10.0
        ]
        
        pending = self.get_pending_instructions()
        if pending:
            latest = pending[-1]
            
            cv2.rectangle(display, (10, 10), (w - 10, 70), (0, 0, 0), -1)
            overlay = display.copy()
            cv2.addWeighted(overlay, 0.8, display, 0.2, 0, display)
            
            from_text = f"来自: {latest.from_technician}"
            cv2.putText(
                display,
                from_text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1
            )
            
            cv2.putText(
                display,
                latest.content,
                (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
        return display
        
    def clear_guidelines(self):
        self._pending_guidelines.clear()


class GestureTeachingSystem:
    def __init__(self):
        self.hand_detector = HandDetector()
        self.gesture_recognizer = GestureRecognizer()
        
        self.gesture_recorder = GestureRecorder(self.hand_detector)
        self.gesture_matcher = GestureMatcher()
        self.holographic_renderer = HolographicRenderer()
        self.remote_instructor = RemoteInstructor()
        
        self._templates: Dict[str, GestureTemplate] = {}
        
        self.event_bus = get_event_bus()
        
    def initialize_standard_templates(self):
        standard_templates = [
            {
                'name': '抓取工具',
                'description': '使用镊子或扳手的手势',
                'difficulty': 1,
                'instructions': ['用拇指和食指捏住工具', '保持稳定握持'],
                'safety_notes': ['确保工具干净无油'],
                'author': '系统模板'
            },
            {
                'name': '旋转螺栓',
                'description': '顺时针或逆时针旋转螺栓',
                'difficulty': 2,
                'instructions': ['握住扳手', '顺时针旋转', '检查松紧'],
                'safety_notes': ['不要过度用力'],
                'author': '系统模板'
            },
            {
                'name': '插拔接头',
                'description': '插拔电气或液压接头',
                'difficulty': 2,
                'instructions': ['对准接头', '平稳插入', '确认锁定'],
                'safety_notes': ['断电后操作', '检查密封'],
                'author': '系统模板'
            },
            {
                'name': '按压按钮',
                'description': '按下控制面板按钮',
                'difficulty': 1,
                'instructions': ['确认按钮位置', '平稳按下'],
                'safety_notes': ['确认操作正确'],
                'author': '系统模板'
            },
            {
                'name': '检查部件',
                'description': '目视检查和触摸检查',
                'difficulty': 1,
                'instructions': ['观察外观', '触摸检查温度', '记录异常'],
                'safety_notes': ['注意高温部件'],
                'author': '系统模板'
            }
        ]
        
        for template_data in standard_templates:
            template = GestureTemplate(
                gesture_id=f"template_{int(time.time())}_{len(self._templates)}",
                name=template_data['name'],
                description=template_data['description'],
                difficulty=template_data['difficulty'],
                instructions=template_data['instructions'],
                safety_notes=template_data['safety_notes'],
                author_id=template_data['author']
            )
            
            self._templates[template.gesture_id] = template
            self.gesture_matcher.add_template(template)
            
            guide = self.holographic_renderer.create_guide_from_template(
                template,
                name=f"指引: {template.name}"
            )
            
        print(f"已初始化 {len(standard_templates)} 个标准手势模板")
        
    def start_recording(self, name: str = "") -> bool:
        return self.gesture_recorder.start_recording(name)
        
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        display = frame.copy()
        info = {}
        
        display, is_recording = self.gesture_recorder.process_frame(display)
        
        if not is_recording:
            hands_info = self.hand_detector.detect(frame)
            
            if hands_info:
                gesture_results = self.gesture_recognizer.recognize_all(hands_info)
                
                if gesture_results:
                    info['gesture'] = gesture_results[0].gesture_type
                    
            display = self.hand_detector.draw_landmarks(display, hands_info)
            
        if self.holographic_renderer.get_active_guide():
            display = self.holographic_renderer.draw_overlay(display)
            
        display = self.remote_instructor.draw_remote_overlay(display)
        
        info['is_recording'] = is_recording
        info['has_active_guide'] = self.holographic_renderer.get_active_guide() is not None
        
        return display, info
        
    def stop_recording_and_save(
        self,
        name: str = "",
        description: str = "",
        instructions: List[str] = None,
        safety_notes: List[str] = None
    ) -> Optional[GestureTemplate]:
        captured = self.gesture_recorder.stop_recording()
        
        if not captured:
            return None
            
        template = GestureTemplate(
            gesture_id=f"template_{int(time.time())}",
            name=name or captured.name,
            description=description,
            difficulty=1,
            instructions=instructions or [],
            safety_notes=safety_notes or [],
            landmarks_sequence=captured.hand_landmarks_sequence,
            hand_positions=captured.palm_positions,
            finger_angles=captured.finger_angles,
            duration=captured.duration
        )
        
        self._templates[template.gesture_id] = template
        self.gesture_matcher.add_template(template)
        
        guide = self.holographic_renderer.create_guide_from_template(template)
        
        print(f"已保存手势模板: {template.name}")
        print(f"   - 已创建全息指引: {guide.name}")
        
        return template
        
    def match_gesture(self, captured: CapturedGesture) -> Tuple[Optional[str], float]:
        return self.gesture_matcher.match(captured)
        
    def start_guide(self, guide_id: str) -> bool:
        return self.holographic_renderer.start_guide(guide_id)
        
    def stop_guide(self):
        self.holographic_renderer.stop_guide()
        
    def next_guide_step(self) -> bool:
        return self.holographic_renderer.next_step()
        
    def previous_guide_step(self) -> bool:
        return self.holographic_renderer.previous_step()
        
    def get_status(self) -> Dict[str, Any]:
        return {
            'templates_count': len(self._templates),
            'guides_count': len(self.holographic_renderer.get_all_guides()),
            'is_recording': self.gesture_recorder.is_recording(),
            'has_active_guide': self.holographic_renderer.get_active_guide() is not None,
            'instructor_mode': self.remote_instructor._is_instructor_mode,
            'student_mode': self.remote_instructor._is_student_mode
        }
        
    def get_all_templates(self) -> List[GestureTemplate]:
        return list(self._templates.values())
        
    def get_all_guides(self) -> List:
        return self.holographic_renderer.get_all_guides()
