import time
import threading
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
import numpy as np

try:
    import pyaudio
    import wave
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("警告: pyaudio 未安装，震动采集功能将不可用")

try:
    from scipy import signal
    from scipy.fft import fft, fftfreq
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("警告: scipy 未安装，高级音频分析功能将不可用")

from .events import (
    VibrationData,
    FaultInfo,
    FaultSeverity,
    EquipmentStatus,
    IndustrialEventType
)
from ..events import get_event_bus


@dataclass
class FaultPattern:
    pattern_id: str = ""
    name: str = ""
    description: str = ""
    
    frequency_ranges: List[Tuple[float, float]] = field(default_factory=list)
    rms_threshold: float = 0.0
    peak_threshold: float = 0.0
    crest_factor_threshold: float = 0.0
    kurtosis_threshold: float = 0.0
    
    severity: FaultSeverity = FaultSeverity.LOW
    confidence_base: float = 0.5
    
    recommended_action: str = ""
    typical_causes: List[str] = field(default_factory=list)


class VibrationAnalyzer:
    FAULT_PATTERNS: List[FaultPattern] = [
        FaultPattern(
            pattern_id="bearing_wear",
            name="轴承磨损",
            description="轴承外圈或内圈磨损，特征频率约为轴转速的2-10倍",
            frequency_ranges=[(500, 2000), (2000, 5000)],
            rms_threshold=0.15,
            peak_threshold=0.8,
            crest_factor_threshold=5.0,
            kurtosis_threshold=4.0,
            severity=FaultSeverity.MEDIUM,
            confidence_base=0.6,
            recommended_action="检查轴承润滑状态，必要时更换轴承",
            typical_causes=["润滑不足", "过载运行", "安装不当", "疲劳失效"]
        ),
        FaultPattern(
            pattern_id="gear_damage",
            name="齿轮损伤",
            description="齿轮齿面磨损或断裂，特征频率与齿轮啮合频率相关",
            frequency_ranges=[(100, 1000), (1000, 3000)],
            rms_threshold=0.2,
            peak_threshold=1.0,
            crest_factor_threshold=6.0,
            kurtosis_threshold=5.0,
            severity=FaultSeverity.HIGH,
            confidence_base=0.7,
            recommended_action="检查齿轮啮合状态，如有断裂需立即停机更换",
            typical_causes=["齿面疲劳", "冲击载荷", "润滑不良", "异物侵入"]
        ),
        FaultPattern(
            pattern_id="unbalance",
            name="转子不平衡",
            description="旋转部件质量分布不均匀，特征频率为1倍转频",
            frequency_ranges=[(10, 100)],
            rms_threshold=0.12,
            peak_threshold=0.5,
            crest_factor_threshold=3.0,
            kurtosis_threshold=3.0,
            severity=FaultSeverity.LOW,
            confidence_base=0.5,
            recommended_action="进行动平衡校正",
            typical_causes=["积灰", "磨损不均", "装配误差", "部件脱落"]
        ),
        FaultPattern(
            pattern_id="misalignment",
            name="轴不对中",
            description="联轴器或轴承座安装不对中，特征频率为2倍转频",
            frequency_ranges=[(20, 200)],
            rms_threshold=0.18,
            peak_threshold=0.7,
            crest_factor_threshold=4.0,
            kurtosis_threshold=3.5,
            severity=FaultSeverity.MEDIUM,
            confidence_base=0.55,
            recommended_action="检查联轴器对中情况，重新校准",
            typical_causes=["安装误差", "基础沉降", "热膨胀", "部件变形"]
        ),
        FaultPattern(
            pattern_id="looseness",
            name="部件松动",
            description="紧固件或配合面松动，特征为冲击性振动",
            frequency_ranges=[(500, 10000)],
            rms_threshold=0.1,
            peak_threshold=0.6,
            crest_factor_threshold=7.0,
            kurtosis_threshold=6.0,
            severity=FaultSeverity.MEDIUM,
            confidence_base=0.65,
            recommended_action="检查紧固件扭矩，重新拧紧",
            typical_causes=["螺栓松动", "配合间隙过大", "轴承游隙"]
        ),
        FaultPattern(
            pattern_id="cavitation",
            name="气蚀",
            description="泵或压缩机中气体析出和溃灭产生的冲击",
            frequency_ranges=[(1000, 10000), (10000, 20000)],
            rms_threshold=0.08,
            peak_threshold=0.4,
            crest_factor_threshold=5.5,
            kurtosis_threshold=4.5,
            severity=FaultSeverity.HIGH,
            confidence_base=0.6,
            recommended_action="检查入口压力，清理过滤器，排除气体",
            typical_causes=["入口压力过低", "流量不足", "气体混入", "堵塞"]
        )
    ]

    def __init__(
        self,
        sampling_rate: int = 44100,
        frame_duration: float = 1.0,
        history_size: int = 100
    ):
        self.sampling_rate = sampling_rate
        self.frame_duration = frame_duration
        self.frame_size = int(sampling_rate * frame_duration)
        
        self._vibration_history: deque = deque(maxlen=history_size)
        self._fault_history: Dict[str, List[FaultInfo]] = {}
        
        self._baseline_rms: Dict[str, float] = {}
        self._baseline_kurtosis: Dict[str, float] = {}
        
        self.event_bus = get_event_bus()
        
        self._lock = threading.Lock()
        
        self._is_monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        self._equipment_status: Dict[str, EquipmentStatus] = {}
        self._active_faults: Dict[str, FaultInfo] = {}

    def set_baseline(
        self,
        equipment_id: str,
        baseline_rms: float,
        baseline_kurtosis: float = 3.0
    ):
        with self._lock:
            self._baseline_rms[equipment_id] = baseline_rms
            self._baseline_kurtosis[equipment_id] = baseline_kurtosis
            
    def analyze(
        self,
        raw_data: np.ndarray,
        equipment_id: str = "default",
        timestamp: Optional[float] = None
    ) -> VibrationData:
        if timestamp is None:
            timestamp = time.time()
            
        data = VibrationData(
            timestamp=timestamp,
            equipment_id=equipment_id,
            raw_data=raw_data.copy(),
            sampling_rate=self.sampling_rate,
            duration=len(raw_data) / self.sampling_rate
        )
        
        self._compute_time_domain_features(data)
        self._compute_frequency_domain_features(data)
        
        with self._lock:
            self._vibration_history.append(data)
            
            if equipment_id not in self._baseline_rms:
                self._baseline_rms[equipment_id] = data.rms_value * 0.8
            if equipment_id not in self._baseline_kurtosis:
                self._baseline_kurtosis[equipment_id] = data.kurtosis * 0.9

        self.event_bus.publish(
            type(None).__name__,
            source="vibration_analyzer",
            data={
                'equipment_id': equipment_id,
                'rms': data.rms_value,
                'peak': data.peak_value,
                'kurtosis': data.kurtosis
            }
        )
        
        return data

    def _compute_time_domain_features(self, data: VibrationData):
        if len(data.raw_data) == 0:
            return
            
        signal = data.raw_data.astype(np.float64)
        
        data.rms_value = np.sqrt(np.mean(signal ** 2))
        data.peak_value = np.max(np.abs(signal))
        
        if data.rms_value > 1e-10:
            data.crest_factor = data.peak_value / data.rms_value
        else:
            data.crest_factor = 0.0
            
        signal_mean = np.mean(signal)
        signal_std = np.std(signal)
        
        if signal_std > 1e-10:
            normalized = (signal - signal_mean) / signal_std
            data.kurtosis = np.mean(normalized ** 4)
        else:
            data.kurtosis = 3.0

    def _compute_frequency_domain_features(self, data: VibrationData):
        if not SCIPY_AVAILABLE or len(data.raw_data) < 256:
            return
            
        try:
            n = len(data.raw_data)
            yf = fft(data.raw_data)
            xf = fftfreq(n, 1 / self.sampling_rate)
            
            positive_mask = xf > 0
            data.frequency_domain = np.abs(yf[positive_mask])
            
            frequencies = xf[positive_mask]
            magnitudes = data.frequency_domain
            
            if len(magnitudes) > 0:
                top_indices = np.argsort(magnitudes)[-5:][::-1]
                data.dominant_frequencies = [float(frequencies[i]) for i in top_indices]
                
        except Exception as e:
            print(f"频域分析错误: {e}")

    def detect_faults(
        self,
        vibration_data: VibrationData
    ) -> List[FaultInfo]:
        detected_faults: List[FaultInfo] = []
        
        equipment_id = vibration_data.equipment_id
        
        baseline_rms = self._baseline_rms.get(equipment_id, 0.05)
        baseline_kurtosis = self._baseline_kurtosis.get(equipment_id, 3.0)
        
        rms_ratio = vibration_data.rms_value / max(baseline_rms, 0.01)
        kurtosis_ratio = vibration_data.kurtosis / max(baseline_kurtosis, 1.0)
        
        for pattern in self.FAULT_PATTERNS:
            confidence = pattern.confidence_base
            matches = 0
            total_checks = 0
            
            total_checks += 1
            if vibration_data.rms_value > pattern.rms_threshold:
                matches += 1
                confidence += 0.1
                
            total_checks += 1
            if vibration_data.peak_value > pattern.peak_threshold:
                matches += 1
                confidence += 0.1
                
            total_checks += 1
            if vibration_data.crest_factor > pattern.crest_factor_threshold:
                matches += 1
                confidence += 0.15
                
            total_checks += 1
            if vibration_data.kurtosis > pattern.kurtosis_threshold:
                matches += 1
                confidence += 0.15
                
            if rms_ratio > 1.5:
                confidence += 0.1
            if kurtosis_ratio > 1.3:
                confidence += 0.1
                
            if vibration_data.dominant_frequencies:
                for freq in vibration_data.dominant_frequencies[:3]:
                    for freq_range in pattern.frequency_ranges:
                        if freq_range[0] <= freq <= freq_range[1]:
                            confidence += 0.1
                            break
                            
            confidence = min(confidence, 0.95)
            
            if matches >= 2 and confidence >= 0.5:
                severity = pattern.severity
                
                if rms_ratio > 3.0 or vibration_data.kurtosis > 8.0:
                    severity = FaultSeverity.CRITICAL
                elif rms_ratio > 2.0 or vibration_data.kurtosis > 6.0:
                    severity = FaultSeverity.HIGH
                
                fault_info = FaultInfo(
                    equipment_id=equipment_id,
                    fault_type=pattern.name,
                    severity=severity,
                    confidence=confidence,
                    detected_at=vibration_data.timestamp,
                    location="",
                    description=f"检测到{pattern.name}信号，RMS={vibration_data.rms_value:.4f}，峰态={vibration_data.kurtosis:.2f}",
                    recommended_action=pattern.recommended_action
                )
                
                detected_faults.append(fault_info)
                
                with self._lock:
                    if equipment_id not in self._fault_history:
                        self._fault_history[equipment_id] = []
                    self._fault_history[equipment_id].append(fault_info)
                    
                    self._active_faults[equipment_id] = fault_info
                    
                    if severity in [FaultSeverity.HIGH, FaultSeverity.CRITICAL]:
                        self._equipment_status[equipment_id] = EquipmentStatus.WARNING
                    else:
                        self._equipment_status[equipment_id] = EquipmentStatus.ONLINE
                        
        return detected_faults

    def get_equipment_status(self, equipment_id: str) -> EquipmentStatus:
        with self._lock:
            return self._equipment_status.get(equipment_id, EquipmentStatus.ONLINE)
            
    def get_active_fault(self, equipment_id: str) -> Optional[FaultInfo]:
        with self._lock:
            return self._active_faults.get(equipment_id)
            
    def clear_fault(self, equipment_id: str):
        with self._lock:
            if equipment_id in self._active_faults:
                del self._active_faults[equipment_id]
            self._equipment_status[equipment_id] = EquipmentStatus.ONLINE
            
    def get_fault_history(
        self,
        equipment_id: str,
        limit: int = 20
    ) -> List[FaultInfo]:
        with self._lock:
            history = self._fault_history.get(equipment_id, [])
            return list(history[-limit:])
            
    def get_recent_vibrations(
        self,
        equipment_id: str,
        limit: int = 10
    ) -> List[VibrationData]:
        with self._lock:
            return [
                v for v in list(self._vibration_history)[-limit:]
                if v.equipment_id == equipment_id
            ]
            
    def get_statistics(
        self,
        equipment_id: str
    ) -> Dict[str, Any]:
        with self._lock:
            vibrations = [
                v for v in self._vibration_history
                if v.equipment_id == equipment_id
            ]
            
            if not vibrations:
                return {}
                
            rms_values = [v.rms_value for v in vibrations]
            peak_values = [v.peak_value for v in vibrations]
            kurtosis_values = [v.kurtosis for v in vibrations]
            
            return {
                'equipment_id': equipment_id,
                'samples_count': len(vibrations),
                'rms_mean': np.mean(rms_values),
                'rms_std': np.std(rms_values),
                'rms_max': np.max(rms_values),
                'peak_mean': np.mean(peak_values),
                'kurtosis_mean': np.mean(kurtosis_values),
                'baseline_rms': self._baseline_rms.get(equipment_id),
                'baseline_kurtosis': self._baseline_kurtosis.get(equipment_id),
                'active_fault': self._active_faults.get(equipment_id) is not None,
                'status': self._equipment_status.get(equipment_id, EquipmentStatus.ONLINE).name
            }


class VibrationCapturer:
    def __init__(
        self,
        sampling_rate: int = 44100,
        channels: int = 1,
        format=None,
        frame_duration: float = 1.0,
        device_index: int = -1
    ):
        self.sampling_rate = sampling_rate
        self.channels = channels
        self.format = format if format is not None else (
            pyaudio.paInt16 if PYAUDIO_AVAILABLE else 8
        )
        self.frame_duration = frame_duration
        self.frame_size = int(sampling_rate * frame_duration)
        self.device_index = device_index
        
        self._pyaudio: Optional[Any] = None
        self._stream: Optional[Any] = None
        
        self._is_recording = False
        self._record_thread: Optional[threading.Thread] = None
        
        self._on_data_callback: Optional[Callable[[np.ndarray], None]] = None
        
        self._captured_data: deque = deque(maxlen=100)
        self._lock = threading.Lock()
        
    def initialize(self) -> bool:
        if not PYAUDIO_AVAILABLE:
            print("无法初始化震动采集器: pyaudio 未安装")
            return False
            
        try:
            self._pyaudio = pyaudio.PyAudio()
            
            if self.device_index < 0:
                device_count = self._pyaudio.get_device_count()
                for i in range(device_count):
                    try:
                        device_info = self._pyaudio.get_device_info_by_index(i)
                        if device_info['maxInputChannels'] > 0:
                            self.device_index = i
                            print(f"选择输入设备: {device_info['name']}")
                            break
                    except Exception:
                        continue
                        
            return True
            
        except Exception as e:
            print(f"初始化震动采集器失败: {e}")
            return False
            
    def set_callback(self, callback: Callable[[np.ndarray], None]):
        self._on_data_callback = callback
        
    def start(self) -> bool:
        if not PYAUDIO_AVAILABLE:
            print("无法启动采集: pyaudio 未安装")
            return False
            
        if self._is_recording:
            return True
            
        try:
            self._stream = self._pyaudio.open(
                format=self.format,
                channels=self.channels,
                rate=self.sampling_rate,
                input=True,
                input_device_index=self.device_index if self.device_index >= 0 else None,
                frames_per_buffer=1024
            )
            
            self._is_recording = True
            self._record_thread = threading.Thread(target=self._record_loop, daemon=True)
            self._record_thread.start()
            
            print("震动采集已启动")
            return True
            
        except Exception as e:
            print(f"启动采集失败: {e}")
            return False
            
    def _record_loop(self):
        accumulated_data = []
        accumulated_frames = 0
        
        while self._is_recording:
            try:
                data = self._stream.read(1024, exception_on_overflow=False)
                audio_data = np.frombuffer(data, dtype=np.int16)
                
                normalized = audio_data.astype(np.float64) / 32768.0
                
                accumulated_data.append(normalized)
                accumulated_frames += len(normalized)
                
                if accumulated_frames >= self.frame_size:
                    combined = np.concatenate(accumulated_data)
                    frame_data = combined[:self.frame_size]
                    
                    with self._lock:
                        self._captured_data.append(frame_data.copy())
                        
                    if self._on_data_callback:
                        self._on_data_callback(frame_data)
                        
                    accumulated_data = [combined[self.frame_size:]] if len(combined) > self.frame_size else []
                    accumulated_frames = len(accumulated_data[0]) if accumulated_data else 0
                    
            except Exception as e:
                print(f"采集错误: {e}")
                time.sleep(0.1)
                
    def stop(self):
        self._is_recording = False
        
        if self._record_thread:
            self._record_thread.join(timeout=2.0)
            
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None
            
        print("震动采集已停止")
        
    def get_latest_data(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._captured_data:
                return self._captured_data[-1].copy()
            return None
            
    def get_recent_data(self, count: int = 5) -> List[np.ndarray]:
        with self._lock:
            return [d.copy() for d in list(self._captured_data)[-count:]]
            
    def generate_test_signal(
        self,
        frequency: float = 100.0,
        amplitude: float = 0.5,
        duration: Optional[float] = None,
        add_noise: bool = True,
        fault_type: Optional[str] = None
    ) -> np.ndarray:
        if duration is None:
            duration = self.frame_duration
            
        n_samples = int(self.sampling_rate * duration)
        t = np.linspace(0, duration, n_samples, endpoint=False)
        
        signal = amplitude * np.sin(2 * np.pi * frequency * t)
        
        if fault_type == "bearing_wear":
            for i in range(3, 8):
                signal += amplitude * 0.2 * np.sin(2 * np.pi * frequency * i * t)
            impulse = np.zeros_like(t)
            impulse_period = int(self.sampling_rate / (frequency / 10))
            for i in range(0, len(t), impulse_period):
                if i + 10 < len(t):
                    impulse[i:i+10] = amplitude * 0.5
            signal += impulse
            
        elif fault_type == "gear_damage":
            for i in range(2, 6):
                signal += amplitude * 0.3 * np.sin(2 * np.pi * frequency * i * t)
            for i in range(0, len(t), int(self.sampling_rate / frequency * 10)):
                if i + 5 < len(t):
                    signal[i:i+5] += amplitude * 0.8
                    
        elif fault_type == "unbalance":
            signal += amplitude * 0.8 * np.sin(2 * np.pi * frequency * t)
            
        elif fault_type == "looseness":
            impulse = np.zeros_like(t)
            for i in range(0, len(t), int(self.sampling_rate / frequency * 5)):
                if i + 20 < len(t):
                    impulse[i:i+20] = amplitude * np.exp(-np.linspace(0, 5, 20))
            signal = impulse
            
        if add_noise:
            noise = np.random.normal(0, amplitude * 0.1, len(t))
            signal += noise
            
        return signal
        
    def close(self):
        self.stop()
        
        if self._pyaudio:
            self._pyaudio.terminate()
            self._pyaudio = None


class VibrationDiagnosisSystem:
    def __init__(
        self,
        sampling_rate: int = 44100,
        frame_duration: float = 1.0
    ):
        self.capturer = VibrationCapturer(
            sampling_rate=sampling_rate,
            frame_duration=frame_duration
        )
        
        self.analyzer = VibrationAnalyzer(
            sampling_rate=sampling_rate,
            frame_duration=frame_duration
        )
        
        self._is_running = False
        self._main_thread: Optional[threading.Thread] = None
        
        self._equipment_configs: Dict[str, Dict[str, Any]] = {}
        
        self.event_bus = get_event_bus()

    def add_equipment(
        self,
        equipment_id: str,
        name: str,
        location: str = "",
        baseline_rms: float = 0.05,
        baseline_kurtosis: float = 3.0
    ):
        self._equipment_configs[equipment_id] = {
            'name': name,
            'location': location,
            'baseline_rms': baseline_rms,
            'baseline_kurtosis': baseline_kurtosis
        }
        
        self.analyzer.set_baseline(equipment_id, baseline_rms, baseline_kurtosis)
        
    def initialize(self) -> bool:
        return self.capturer.initialize()
        
    def start(self) -> bool:
        if not self.capturer.initialize():
            print("警告: 无法初始化音频设备，使用模拟数据")
            
        self.capturer.set_callback(self._on_data_captured)
        
        self._is_running = True
        
        if PYAUDIO_AVAILABLE:
            self.capturer.start()
            
        self._main_thread = threading.Thread(target=self._main_loop, daemon=True)
        self._main_thread.start()
        
        print("震动诊断系统已启动")
        return True
        
    def _on_data_captured(self, data: np.ndarray):
        for equipment_id in self._equipment_configs:
            vibration_data = self.analyzer.analyze(
                raw_data=data,
                equipment_id=equipment_id
            )
            
            faults = self.analyzer.detect_faults(vibration_data)
            
            for fault in faults:
                print(f"[震动诊断] 设备 {equipment_id} 检测到故障: {fault.fault_type}")
                print(f"   - 置信度: {fault.confidence:.1%}")
                print(f"   - 严重程度: {fault.severity.name}")
                print(f"   - 建议: {fault.recommended_action}")

    def _main_loop(self):
        counter = 0
        
        while self._is_running:
            if not PYAUDIO_AVAILABLE:
                counter += 1
                
                fault_type = None
                if counter % 30 == 0:
                    fault_type = "bearing_wear"
                elif counter % 45 == 0:
                    fault_type = "gear_damage"
                    
                test_data = self.capturer.generate_test_signal(
                    frequency=60.0,
                    amplitude=0.3,
                    fault_type=fault_type
                )
                
                for equipment_id in self._equipment_configs:
                    vibration_data = self.analyzer.analyze(
                        raw_data=test_data,
                        equipment_id=equipment_id
                    )
                    
                    faults = self.analyzer.detect_faults(vibration_data)
                    
                    for fault in faults:
                        print(f"[模拟诊断] 设备 {equipment_id} 检测到故障: {fault.fault_type}")
                        print(f"   - RMS: {vibration_data.rms_value:.4f}")
                        print(f"   - 置信度: {fault.confidence:.1%}")
                        
            time.sleep(self.capturer.frame_duration)
            
    def stop(self):
        self._is_running = False
        
        if self._main_thread:
            self._main_thread.join(timeout=2.0)
            
        self.capturer.stop()
        
        print("震动诊断系统已停止")
        
    def get_status(self) -> Dict[str, Any]:
        result = {
            'is_running': self._is_running,
            'equipment_count': len(self._equipment_configs),
            'equipment_status': {}
        }
        
        for equipment_id, config in self._equipment_configs.items():
            status = self.analyzer.get_equipment_status(equipment_id)
            active_fault = self.analyzer.get_active_fault(equipment_id)
            stats = self.analyzer.get_statistics(equipment_id)
            
            result['equipment_status'][equipment_id] = {
                'name': config['name'],
                'location': config['location'],
                'status': status.name,
                'has_active_fault': active_fault is not None,
                'statistics': stats
            }
            
        return result
        
    def get_equipment_details(self, equipment_id: str) -> Dict[str, Any]:
        config = self._equipment_configs.get(equipment_id)
        if not config:
            return {}
            
        status = self.analyzer.get_equipment_status(equipment_id)
        active_fault = self.analyzer.get_active_fault(equipment_id)
        fault_history = self.analyzer.get_fault_history(equipment_id, limit=20)
        recent_vibrations = self.analyzer.get_recent_vibrations(equipment_id, limit=10)
        
        return {
            'equipment_id': equipment_id,
            'config': config,
            'status': status.name,
            'active_fault': active_fault.to_dict() if active_fault else None,
            'fault_history': [f.to_dict() for f in fault_history],
            'recent_vibrations': [
                {
                    'timestamp': v.timestamp,
                    'rms': v.rms_value,
                    'peak': v.peak_value,
                    'kurtosis': v.kurtosis,
                    'crest_factor': v.crest_factor
                }
                for v in recent_vibrations
            ]
        }

    def clear_fault(self, equipment_id: str):
        self.analyzer.clear_fault(equipment_id)
