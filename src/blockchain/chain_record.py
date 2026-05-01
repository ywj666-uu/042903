import hashlib
import json
import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import copy


class RecordType(Enum):
    MAINTENANCE_START = "maintenance_start"
    MAINTENANCE_STEP = "maintenance_step"
    MAINTENANCE_COMPLETE = "maintenance_complete"
    SENSOR_READING = "sensor_reading"
    ANOMALY_DETECTED = "anomaly_detected"
    AR_OVERLAY = "ar_overlay"
    HAPTIC_FEEDBACK = "haptic_feedback"
    DEFORMATION_UPDATE = "deformation_update"
    EQUIPMENT_STATUS = "equipment_status"
    USER_ACTION = "user_action"


class VerificationStatus(Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    INVALID = "invalid"


@dataclass
class ChainRecord:
    record_id: str = ""
    
    record_type: RecordType = RecordType.MAINTENANCE_STEP
    
    timestamp: float = field(default_factory=time.time)
    
    equipment_id: str = ""
    maintenance_session_id: str = ""
    
    step_number: int = 0
    total_steps: int = 0
    
    action_description: str = ""
    action_parameters: Dict[str, Any] = field(default_factory=dict)
    
    sensor_data: Dict[str, Any] = field(default_factory=dict)
    visual_hash: str = ""
    
    operator_id: str = ""
    location: str = ""
    
    previous_hash: str = ""
    block_hash: str = ""
    
    verification_status: VerificationStatus = VerificationStatus.PENDING
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def calculate_hash(self) -> str:
        hash_content = {
            'record_id': self.record_id,
            'record_type': self.record_type.value,
            'timestamp': self.timestamp,
            'equipment_id': self.equipment_id,
            'maintenance_session_id': self.maintenance_session_id,
            'step_number': self.step_number,
            'action_description': self.action_description,
            'action_parameters': self.action_parameters,
            'sensor_data': self.sensor_data,
            'visual_hash': self.visual_hash,
            'operator_id': self.operator_id,
            'location': self.location,
            'previous_hash': self.previous_hash
        }
        
        json_str = json.dumps(hash_content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(json_str.encode('utf-8')).hexdigest()
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'record_id': self.record_id,
            'record_type': self.record_type.value,
            'timestamp': self.timestamp,
            'equipment_id': self.equipment_id,
            'maintenance_session_id': self.maintenance_session_id,
            'step_number': self.step_number,
            'total_steps': self.total_steps,
            'action_description': self.action_description,
            'action_parameters': self.action_parameters,
            'sensor_data': self.sensor_data,
            'visual_hash': self.visual_hash,
            'operator_id': self.operator_id,
            'location': self.location,
            'previous_hash': self.previous_hash,
            'block_hash': self.block_hash,
            'verification_status': self.verification_status.value,
            'metadata': self.metadata
        }
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ChainRecord':
        return cls(
            record_id=data.get('record_id', ''),
            record_type=RecordType(data.get('record_type', 'maintenance_step')),
            timestamp=data.get('timestamp', time.time()),
            equipment_id=data.get('equipment_id', ''),
            maintenance_session_id=data.get('maintenance_session_id', ''),
            step_number=data.get('step_number', 0),
            total_steps=data.get('total_steps', 0),
            action_description=data.get('action_description', ''),
            action_parameters=data.get('action_parameters', {}),
            sensor_data=data.get('sensor_data', {}),
            visual_hash=data.get('visual_hash', ''),
            operator_id=data.get('operator_id', ''),
            location=data.get('location', ''),
            previous_hash=data.get('previous_hash', ''),
            block_hash=data.get('block_hash', ''),
            verification_status=VerificationStatus(data.get('verification_status', 'pending')),
            metadata=data.get('metadata', {})
        )


@dataclass
class MaintenanceSession:
    session_id: str = ""
    
    equipment_id: str = ""
    equipment_model: str = ""
    
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0
    
    operator_id: str = ""
    location: str = ""
    
    task_description: str = ""
    
    records: List[ChainRecord] = field(default_factory=list)
    
    session_hash: str = ""
    is_verified: bool = False
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_record(self, record: ChainRecord):
        record.maintenance_session_id = self.session_id
        
        if self.records:
            record.previous_hash = self.records[-1].block_hash
        else:
            record.previous_hash = "0" * 64
            
        record.block_hash = record.calculate_hash()
        
        self.records.append(record)
        
    def calculate_session_hash(self) -> str:
        hash_content = {
            'session_id': self.session_id,
            'equipment_id': self.equipment_id,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'operator_id': self.operator_id,
            'task_description': self.task_description,
            'record_hashes': [r.block_hash for r in self.records]
        }
        
        json_str = json.dumps(hash_content, sort_keys=True, ensure_ascii=False)
        self.session_hash = hashlib.sha256(json_str.encode('utf-8')).hexdigest()
        return self.session_hash
        
    def get_duration(self) -> float:
        if self.end_time > self.start_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time
        
    def get_progress(self) -> float:
        if not self.records:
            return 0.0
            
        total_steps = 0
        completed_steps = 0
        
        for record in self.records:
            if record.total_steps > total_steps:
                total_steps = record.total_steps
            if record.step_number > completed_steps:
                completed_steps = record.step_number
                
        if total_steps > 0:
            return completed_steps / total_steps
        return 0.0
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            'session_id': self.session_id,
            'equipment_id': self.equipment_id,
            'equipment_model': self.equipment_model,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'operator_id': self.operator_id,
            'location': self.location,
            'task_description': self.task_description,
            'records': [r.to_dict() for r in self.records],
            'session_hash': self.session_hash,
            'is_verified': self.is_verified,
            'metadata': self.metadata
        }


class BlockchainLedger:
    GENESIS_HASH = "0" * 64
    
    def __init__(self, max_sessions: int = 1000):
        self._sessions: Dict[str, MaintenanceSession] = {}
        self._active_session: Optional[MaintenanceSession] = None
        
        self._max_sessions = max_sessions
        self._session_history: deque = deque(maxlen=max_sessions)
        
        self._operator_id: str = "default_operator"
        self._location: str = "default_location"
        
        self._pending_records: deque = deque(maxlen=100)
        
        self._verification_enabled: bool = True
        
    def set_operator(self, operator_id: str):
        self._operator_id = operator_id
        
    def set_location(self, location: str):
        self._location = location
        
    def generate_id(self, prefix: str = "REC") -> str:
        timestamp = int(time.time() * 1000)
        random_part = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
        return f"{prefix}_{timestamp}_{random_part}"
        
    def start_maintenance_session(
        self,
        equipment_id: str,
        equipment_model: str = "",
        task_description: str = ""
    ) -> MaintenanceSession:
        if self._active_session:
            print(f"[警告] 存在活跃的会话，先结束之前的会话")
            self.end_maintenance_session()
            
        session = MaintenanceSession(
            session_id=self.generate_id("SES"),
            equipment_id=equipment_id,
            equipment_model=equipment_model,
            operator_id=self._operator_id,
            location=self._location,
            task_description=task_description
        )
        
        self._active_session = session
        self._sessions[session.session_id] = session
        
        start_record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=RecordType.MAINTENANCE_START,
            equipment_id=equipment_id,
            action_description=f"开始维修任务: {task_description}",
            operator_id=self._operator_id,
            location=self._location
        )
        
        session.add_record(start_record)
        
        print(f"[区块链] 开始维修会话: {session.session_id}")
        print(f"  设备: {equipment_id} ({equipment_model})")
        print(f"  任务: {task_description}")
        
        return session
        
    def end_maintenance_session(self) -> Optional[MaintenanceSession]:
        if not self._active_session:
            return None
            
        end_record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=RecordType.MAINTENANCE_COMPLETE,
            equipment_id=self._active_session.equipment_id,
            action_description="维修任务完成",
            operator_id=self._operator_id,
            location=self._location
        )
        
        self._active_session.add_record(end_record)
        self._active_session.end_time = time.time()
        self._active_session.calculate_session_hash()
        
        if self._verification_enabled:
            self._active_session.is_verified = self._verify_session(self._active_session)
            
        self._session_history.append(self._active_session.session_id)
        
        completed_session = self._active_session
        self._active_session = None
        
        print(f"[区块链] 结束维修会话: {completed_session.session_id}")
        print(f"  耗时: {completed_session.get_duration():.1f}秒")
        print(f"  记录数: {len(completed_session.records)}")
        print(f"  会话哈希: {completed_session.session_hash[:16]}...")
        
        return completed_session
        
    def record_maintenance_step(
        self,
        step_number: int,
        total_steps: int,
        action_description: str,
        action_parameters: Optional[Dict[str, Any]] = None,
        sensor_data: Optional[Dict[str, Any]] = None,
        visual_frame=None
    ) -> Optional[ChainRecord]:
        if not self._active_session:
            print("[警告] 没有活跃的维修会话")
            return None
            
        visual_hash = ""
        if visual_frame is not None:
            if hasattr(visual_frame, 'tobytes'):
                visual_hash = hashlib.sha256(visual_frame.tobytes()).hexdigest()
                
        record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=RecordType.MAINTENANCE_STEP,
            equipment_id=self._active_session.equipment_id,
            step_number=step_number,
            total_steps=total_steps,
            action_description=action_description,
            action_parameters=action_parameters or {},
            sensor_data=sensor_data or {},
            visual_hash=visual_hash,
            operator_id=self._operator_id,
            location=self._location
        )
        
        self._active_session.add_record(record)
        
        print(f"[区块链] 记录步骤 {step_number}/{total_steps}: {action_description[:40]}...")
        
        return record
        
    def record_sensor_data(
        self,
        sensor_type: str,
        value: float,
        unit: str = "",
        is_anomaly: bool = False,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[ChainRecord]:
        if not self._active_session:
            return None
            
        record_type = RecordType.ANOMALY_DETECTED if is_anomaly else RecordType.SENSOR_READING
        
        sensor_data = {
            'type': sensor_type,
            'value': value,
            'unit': unit,
            'is_anomaly': is_anomaly
        }
        
        if metadata:
            sensor_data.update(metadata)
            
        record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=record_type,
            equipment_id=self._active_session.equipment_id,
            action_description=f"传感器数据: {sensor_type} = {value}{unit}",
            sensor_data=sensor_data,
            operator_id=self._operator_id,
            location=self._location
        )
        
        self._active_session.add_record(record)
        
        if is_anomaly:
            print(f"[区块链] 记录异常传感器数据: {sensor_type} = {value}{unit}")
            
        return record
        
    def record_ar_overlay(
        self,
        object_id: str,
        object_type: str,
        position: List[float],
        is_occluded: bool = False
    ) -> Optional[ChainRecord]:
        if not self._active_session:
            return None
            
        record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=RecordType.AR_OVERLAY,
            equipment_id=self._active_session.equipment_id,
            action_description=f"AR叠加: {object_type} - {object_id}",
            action_parameters={
                'object_id': object_id,
                'object_type': object_type,
                'position': position,
                'is_occluded': is_occluded
            },
            operator_id=self._operator_id,
            location=self._location
        )
        
        self._active_session.add_record(record)
        
        return record
        
    def record_deformation(
        self,
        gaussian_id: int,
        scale_change: float,
        temperature_change: float,
        severity: int
    ) -> Optional[ChainRecord]:
        if not self._active_session:
            return None
            
        record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=RecordType.DEFORMATION_UPDATE,
            equipment_id=self._active_session.equipment_id,
            action_description=f"形变更新: 高斯点 {gaussian_id}",
            action_parameters={
                'gaussian_id': gaussian_id,
                'scale_change_percent': scale_change,
                'temperature_change': temperature_change,
                'severity': severity
            },
            operator_id=self._operator_id,
            location=self._location
        )
        
        self._active_session.add_record(record)
        
        if severity >= 2:
            print(f"[区块链] 记录严重形变: 高斯点 {gaussian_id}, 变化: {scale_change:.1f}%")
            
        return record
        
    def record_haptic_feedback(
        self,
        hand_side: str,
        finger: str,
        force: float,
        vibration_frequency: float
    ) -> Optional[ChainRecord]:
        if not self._active_session:
            return None
            
        record = ChainRecord(
            record_id=self.generate_id("REC"),
            record_type=RecordType.HAPTIC_FEEDBACK,
            equipment_id=self._active_session.equipment_id,
            action_description=f"力反馈: {hand_side}手 - {finger}",
            action_parameters={
                'hand_side': hand_side,
                'finger': finger,
                'force': force,
                'vibration_frequency': vibration_frequency
            },
            operator_id=self._operator_id,
            location=self._location
        )
        
        self._active_session.add_record(record)
        
        return record
        
    def _verify_session(self, session: MaintenanceSession) -> bool:
        if len(session.records) < 2:
            return False
            
        for i in range(1, len(session.records)):
            current = session.records[i]
            previous = session.records[i - 1]
            
            if current.previous_hash != previous.block_hash:
                return False
                
            calculated_hash = current.calculate_hash()
            if current.block_hash != calculated_hash:
                return False
                
        return True
        
    def verify_all_sessions(self) -> Dict[str, bool]:
        results = {}
        for session_id, session in self._sessions.items():
            results[session_id] = self._verify_session(session)
        return results
        
    def get_active_session(self) -> Optional[MaintenanceSession]:
        return self._active_session
        
    def get_session(self, session_id: str) -> Optional[MaintenanceSession]:
        return self._sessions.get(session_id)
        
    def get_equipment_history(
        self,
        equipment_id: str,
        limit: int = 10
    ) -> List[MaintenanceSession]:
        sessions = []
        for session_id in reversed(self._session_history):
            session = self._sessions.get(session_id)
            if session and session.equipment_id == equipment_id:
                sessions.append(session)
                if len(sessions) >= limit:
                    break
        return sessions
        
    def get_statistics(self) -> Dict[str, Any]:
        stats = {
            'total_sessions': len(self._sessions),
            'active_session': self._active_session.session_id if self._active_session else None,
            'verified_sessions': sum(1 for s in self._sessions.values() if s.is_verified),
            'operator_id': self._operator_id,
            'location': self._location
        }
        
        if self._active_session:
            stats['active_session_records'] = len(self._active_session.records)
            stats['active_session_duration'] = self._active_session.get_duration()
            
        return stats
        
    def export_session_json(self, session_id: str) -> str:
        session = self._sessions.get(session_id)
        if not session:
            return "{}"
            
        return json.dumps(session.to_dict(), indent=2, ensure_ascii=False)
        
    def import_session_json(self, json_str: str) -> Optional[MaintenanceSession]:
        try:
            data = json.loads(json_str)
            
            session = MaintenanceSession(
                session_id=data.get('session_id', ''),
                equipment_id=data.get('equipment_id', ''),
                equipment_model=data.get('equipment_model', ''),
                start_time=data.get('start_time', time.time()),
                end_time=data.get('end_time', 0.0),
                operator_id=data.get('operator_id', ''),
                location=data.get('location', ''),
                task_description=data.get('task_description', ''),
                session_hash=data.get('session_hash', ''),
                is_verified=data.get('is_verified', False),
                metadata=data.get('metadata', {})
            )
            
            for record_data in data.get('records', []):
                record = ChainRecord.from_dict(record_data)
                session.records.append(record)
                
            self._sessions[session.session_id] = session
            
            return session
            
        except Exception:
            return None
            
    def clear(self):
        if self._active_session:
            self.end_maintenance_session()
            
        self._sessions.clear()
        self._session_history.clear()
        self._pending_records.clear()


class EquipmentHealthArchive:
    def __init__(self):
        self._equipment_records: Dict[str, List[Dict[str, Any]]] = {}
        
    def add_health_record(
        self,
        equipment_id: str,
        timestamp: float,
        health_score: float,
        sensors: Dict[str, float],
        session_id: str = "",
        notes: str = ""
    ):
        record = {
            'timestamp': timestamp,
            'health_score': health_score,
            'sensors': sensors.copy(),
            'session_id': session_id,
            'notes': notes
        }
        
        if equipment_id not in self._equipment_records:
            self._equipment_records[equipment_id] = []
            
        self._equipment_records[equipment_id].append(record)
        
    def get_health_history(
        self,
        equipment_id: str,
        start_time: float = 0.0,
        end_time: float = None
    ) -> List[Dict[str, Any]]:
        if equipment_id not in self._equipment_records:
            return []
            
        if end_time is None:
            end_time = time.time()
            
        records = []
        for record in self._equipment_records[equipment_id]:
            if start_time <= record['timestamp'] <= end_time:
                records.append(record)
                
        return sorted(records, key=lambda r: r['timestamp'])
        
    def get_latest_health(self, equipment_id: str) -> Optional[Dict[str, Any]]:
        if equipment_id not in self._equipment_records:
            return None
            
        if not self._equipment_records[equipment_id]:
            return None
            
        return self._equipment_records[equipment_id][-1]
        
    def export_full_lifecycle(self, equipment_id: str) -> Dict[str, Any]:
        history = self.get_health_history(equipment_id)
        
        if not history:
            return {}
            
        scores = [r['health_score'] for r in history]
        
        return {
            'equipment_id': equipment_id,
            'total_records': len(history),
            'first_record_time': history[0]['timestamp'],
            'last_record_time': history[-1]['timestamp'],
            'min_health_score': min(scores),
            'max_health_score': max(scores),
            'avg_health_score': sum(scores) / len(scores),
            'history': history
        }
