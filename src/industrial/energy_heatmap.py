import time
import threading
from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
from datetime import datetime, timedelta
import numpy as np
import cv2

from .events import (
    EnergyData,
    HeatmapCell,
    OptimizationRecommendation,
    EquipmentStatus,
    IndustrialEventType
)
from ..events import get_event_bus


@dataclass
class PeakHourConfig:
    morning_peak_start: str = "08:00"
    morning_peak_end: str = "12:00"
    afternoon_peak_start: str = "13:00"
    afternoon_peak_end: str = "17:00"
    evening_peak_start: str = "18:00"
    evening_peak_end: str = "22:00"
    
    peak_price_multiplier: float = 1.5
    off_peak_discount: float = 0.5
    night_price: float = 0.3


@dataclass
class EquipmentEnergyProfile:
    equipment_id: str = ""
    name: str = ""
    
    rated_power_kw: float = 0.0
    typical_usage_hours: float = 8.0
    
    peak_usage_ratio: float = 1.0
    off_peak_usage_ratio: float = 0.3
    
    is_critical: bool = False
    can_shift: bool = True
    
    optimal_start_hour: int = 0
    optimal_end_hour: int = 24
    
    historical_data: List[Dict[str, Any]] = field(default_factory=list)


class EnergyDataCollector:
    def __init__(
        self,
        collection_interval: float = 1.0,
        history_size: int = 10000
    ):
        self.collection_interval = collection_interval
        self._history: deque = deque(maxlen=history_size)
        
        self._equipment_data: Dict[str, List[EnergyData]] = {}
        
        self._is_collecting = False
        self._collect_thread: Optional[threading.Thread] = None
        
        self._lock = threading.Lock()
        
    def add_equipment(
        self,
        equipment_id: str,
        name: str = "",
        rated_power_kw: float = 10.0
    ):
        with self._lock:
            if equipment_id not in self._equipment_data:
                self._equipment_data[equipment_id] = []
                
    def record_data(
        self,
        equipment_id: str,
        current_a: float,
        voltage_v: float = 380.0,
        temperature_c: float = 25.0,
        humidity_rh: float = 50.0,
        vibration_level: float = 0.0
    ) -> Optional[EnergyData]:
        with self._lock:
            if equipment_id not in self._equipment_data:
                return None
                
            power_kw = (current_a * voltage_v * np.sqrt(3) * 0.85) / 1000.0
            
            now = datetime.now()
            hour = now.hour
            
            is_peak_hour = self._is_peak_hour(hour)
            
            data = EnergyData(
                equipment_id=equipment_id,
                current_a=current_a,
                voltage_v=voltage_v,
                power_kw=power_kw,
                temperature_c=temperature_c,
                humidity_rh=humidity_rh,
                vibration_level=vibration_level,
                is_peak_hour=is_peak_hour
            )
            
            self._equipment_data[equipment_id].append(data)
            self._history.append(data)
            
            return data
            
    def _is_peak_hour(self, hour: int) -> bool:
        return (8 <= hour < 12) or (13 <= hour < 17) or (18 <= hour < 22)
        
    def get_equipment_data(
        self,
        equipment_id: str,
        limit: int = 100
    ) -> List[EnergyData]:
        with self._lock:
            if equipment_id not in self._equipment_data:
                return []
            return list(self._equipment_data[equipment_id])[-limit:]
            
    def get_total_power(self) -> float:
        with self._lock:
            total = 0.0
            for equipment_id, data_list in self._equipment_data.items():
                if data_list:
                    total += data_list[-1].power_kw
            return total
            
    def get_statistics(
        self,
        equipment_id: Optional[str] = None,
        hours: int = 24
    ) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            cutoff = now - hours * 3600
            
            relevant_data = []
            
            if equipment_id:
                if equipment_id in self._equipment_data:
                    relevant_data = [
                        d for d in self._equipment_data[equipment_id]
                        if d.timestamp >= cutoff
                    ]
            else:
                for eq_id, data_list in self._equipment_data.items():
                    relevant_data.extend([
                        d for d in data_list
                        if d.timestamp >= cutoff
                    ])
                    
            if not relevant_data:
                return {}
                
            power_values = [d.power_kw for d in relevant_data]
            temp_values = [d.temperature_c for d in relevant_data]
            current_values = [d.current_a for d in relevant_data]
            
            peak_data = [d for d in relevant_data if d.is_peak_hour]
            off_peak_data = [d for d in relevant_data if not d.is_peak_hour]
            
            stats = {
                'period_hours': hours,
                'data_points': len(relevant_data),
                'total_energy_kwh': sum(power_values) * (hours / len(power_values)) if power_values else 0,
                'power': {
                    'min': min(power_values) if power_values else 0,
                    'max': max(power_values) if power_values else 0,
                    'mean': np.mean(power_values) if power_values else 0,
                    'std': np.std(power_values) if len(power_values) > 1 else 0
                },
                'temperature': {
                    'min': min(temp_values) if temp_values else 0,
                    'max': max(temp_values) if temp_values else 0,
                    'mean': np.mean(temp_values) if temp_values else 0
                },
                'current': {
                    'min': min(current_values) if current_values else 0,
                    'max': max(current_values) if current_values else 0,
                    'mean': np.mean(current_values) if current_values else 0
                },
                'peak_hours': {
                    'count': len(peak_data),
                    'avg_power': np.mean([d.power_kw for d in peak_data]) if peak_data else 0
                },
                'off_peak_hours': {
                    'count': len(off_peak_data),
                    'avg_power': np.mean([d.power_kw for d in off_peak_data]) if off_peak_data else 0
                }
            }
            
            return stats


class HeatmapGenerator:
    COLOR_MAP = [
        (0, 0, 255),
        (0, 100, 255),
        (0, 200, 255),
        (0, 255, 255),
        (0, 255, 100),
        (100, 255, 0),
        (200, 255, 0),
        (255, 255, 0),
        (255, 200, 0),
        (255, 100, 0),
        (255, 0, 0),
        (200, 0, 0),
    ]

    def __init__(
        self,
        grid_rows: int = 10,
        grid_cols: int = 15,
        history_size: int = 100
    ):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        
        self._cells: List[HeatmapCell] = []
        self._initialize_grid()
        
        self._history: deque = deque(maxlen=history_size)
        
        self._equipment_positions: Dict[str, Tuple[int, int]] = {}
        
    def _initialize_grid(self):
        self._cells = []
        
        cell_width = 1.0 / self.grid_cols
        cell_height = 1.0 / self.grid_rows
        
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                cell = HeatmapCell(
                    row=row,
                    col=col,
                    x=col * cell_width,
                    y=row * cell_height,
                    width=cell_width,
                    height=cell_height
                )
                self._cells.append(cell)
                
    def set_equipment_position(
        self,
        equipment_id: str,
        row: int,
        col: int
    ):
        if 0 <= row < self.grid_rows and 0 <= col < self.grid_cols:
            self._equipment_positions[equipment_id] = (row, col)
            
    def update_heatmap(
        self,
        equipment_powers: Dict[str, float],
        equipment_temperatures: Optional[Dict[str, float]] = None
    ):
        for cell in self._cells:
            cell.power_density = 0.0
            cell.temperature = 25.0
            cell.equipment_count = 0
            cell.equipment_ids = []
            
        for equipment_id, power in equipment_powers.items():
            if equipment_id in self._equipment_positions:
                row, col = self._equipment_positions[equipment_id]
                cell_index = row * self.grid_cols + col
                
                if 0 <= cell_index < len(self._cells):
                    cell = self._cells[cell_index]
                    cell.power_density += power
                    cell.equipment_count += 1
                    cell.equipment_ids.append(equipment_id)
                    
                    if equipment_temperatures and equipment_id in equipment_temperatures:
                        cell.temperature = max(cell.temperature, equipment_temperatures[equipment_id])
                        
        max_density = max((cell.power_density for cell in self._cells), default=0.001)
        
        for cell in self._cells:
            intensity = cell.power_density / max_density if max_density > 0 else 0.0
            intensity = min(1.0, intensity)
            cell.intensity = intensity
            
            color_index = int(intensity * (len(self.COLOR_MAP) - 1))
            cell.color = self.COLOR_MAP[color_index]
            
        self._history.append({
            'timestamp': time.time(),
            'cells': [(c.row, c.col, c.power_density, c.intensity) for c in self._cells]
        })
        
    def get_cell(self, row: int, col: int) -> Optional[HeatmapCell]:
        index = row * self.grid_cols + col
        if 0 <= index < len(self._cells):
            return self._cells[index]
        return None
        
    def get_hottest_cells(self, count: int = 5) -> List[HeatmapCell]:
        sorted_cells = sorted(
            self._cells,
            key=lambda c: c.power_density,
            reverse=True
        )
        return sorted_cells[:count]
        
    def get_coldest_cells(self, count: int = 5) -> List[HeatmapCell]:
        sorted_cells = sorted(
            self._cells,
            key=lambda c: c.power_density
        )
        return [c for c in sorted_cells if c.power_density > 0][:count]
        
    def generate_heatmap_image(
        self,
        width: int = 800,
        height: int = 600,
        draw_grid: bool = True,
        draw_labels: bool = True
    ) -> np.ndarray:
        image = np.zeros((height, width, 3), dtype=np.uint8)
        
        cell_width = width // self.grid_cols
        cell_height = height // self.grid_rows
        
        for cell in self._cells:
            x1 = int(cell.x * width)
            y1 = int(cell.y * height)
            x2 = x1 + cell_width
            y2 = y1 + cell_height
            
            if cell.intensity > 0:
                color = cell.color
                
                cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
                
                if cell.intensity < 0.9:
                    overlay = image.copy()
                    alpha = 0.5 + cell.intensity * 0.5
                    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                    
            if draw_grid:
                cv2.rectangle(image, (x1, y1), (x2, y2), (50, 50, 50), 1)
                
            if draw_labels and cell.equipment_count > 0:
                label = f"{cell.power_density:.1f}kW"
                cv2.putText(
                    image,
                    label,
                    (x1 + 5, y1 + cell_height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )
                
        return image
        
    def get_heatmap_overlay(
        self,
        background: np.ndarray,
        alpha: float = 0.6
    ) -> np.ndarray:
        h, w = background.shape[:2]
        
        heatmap = self.generate_heatmap_image(w, h, draw_grid=False, draw_labels=False)
        
        overlay = cv2.addWeighted(background, 1 - alpha, heatmap, alpha, 0)
        
        return overlay


class EnergyOptimizer:
    def __init__(
        self,
        electricity_price: float = 0.65,
        peak_price_multiplier: float = 1.5,
        off_peak_discount: float = 0.5
    ):
        self.electricity_price = electricity_price
        self.peak_price_multiplier = peak_price_multiplier
        self.off_peak_discount = off_peak_discount
        
        self._equipment_profiles: Dict[str, EquipmentEnergyProfile] = {}
        
        self._recommendations: deque = deque(maxlen=100)
        
    def add_equipment_profile(self, profile: EquipmentEnergyProfile):
        self._equipment_profiles[profile.equipment_id] = profile
        
    def get_hourly_price(self, hour: int) -> float:
        base_price = self.electricity_price
        
        if (8 <= hour < 12) or (13 <= hour < 17):
            return base_price * self.peak_price_multiplier
        elif (22 <= hour < 24) or (0 <= hour < 6):
            return base_price * self.off_peak_discount
        else:
            return base_price
            
    def calculate_cost(
        self,
        power_kw: float,
        duration_hours: float,
        start_hour: int = 8
    ) -> float:
        total_cost = 0.0
        
        for hour_offset in range(int(np.ceil(duration_hours))):
            hour = (start_hour + hour_offset) % 24
            hourly_price = self.get_hourly_price(hour)
            
            hour_fraction = min(1.0, duration_hours - hour_offset)
            hour_cost = power_kw * hour_fraction * hourly_price
            
            total_cost += hour_cost
            
        return total_cost
        
    def find_optimal_time(
        self,
        equipment_id: str,
        duration_hours: float
    ) -> Dict[str, Any]:
        if equipment_id not in self._equipment_profiles:
            return {}
            
        profile = self._equipment_profiles[equipment_id]
        
        if not profile.can_shift:
            return {
                'optimal': False,
                'message': f"设备 {profile.name} 为关键设备，无法错峰"
            }
            
        costs = []
        for hour in range(24):
            cost = self.calculate_cost(
                profile.rated_power_kw,
                duration_hours,
                hour
            )
            costs.append((hour, cost))
            
        sorted_costs = sorted(costs, key=lambda x: x[1])
        
        current_hour = datetime.now().hour
        current_cost = self.calculate_cost(
            profile.rated_power_kw,
            duration_hours,
            current_hour
        )
        
        optimal_hour, optimal_cost = sorted_costs[0]
        
        savings = current_cost - optimal_cost
        savings_percent = (savings / current_cost * 100) if current_cost > 0 else 0
        
        return {
            'equipment_id': equipment_id,
            'equipment_name': profile.name,
            'current_hour': current_hour,
            'current_cost': current_cost,
            'optimal_hour': optimal_hour,
            'optimal_cost': optimal_cost,
            'savings': savings,
            'savings_percent': savings_percent,
            'duration_hours': duration_hours,
            'is_critical': profile.is_critical,
            'can_shift': profile.can_shift
        }
        
    def generate_recommendations(
        self,
        equipment_powers: Dict[str, float],
        threshold_savings: float = 10.0
    ) -> List[OptimizationRecommendation]:
        recommendations = []
        
        current_hour = datetime.now().hour
        is_peak = (8 <= current_hour < 12) or (13 <= current_hour < 17)
        
        if not is_peak:
            return []
            
        for equipment_id, power in equipment_powers.items():
            if equipment_id not in self._equipment_profiles:
                continue
                
            profile = self._equipment_profiles[equipment_id]
            
            if not profile.can_shift:
                continue
                
            optimal_info = self.find_optimal_time(equipment_id, 1.0)
            
            if optimal_info.get('savings', 0) >= threshold_savings:
                recommendation = OptimizationRecommendation(
                    recommendation_id=f"rec_{int(time.time())}_{equipment_id}",
                    priority=1 if optimal_info['savings'] > 50 else 2,
                    type='load_shift',
                    title=f"建议将 {profile.name} 移至非峰时段",
                    description=f"当前时段电价较高，建议将 {profile.name} 移至 {optimal_info['optimal_hour']}:00 运行",
                    estimated_savings_kwh=power * 2,
                    estimated_savings_rmb=optimal_info['savings'],
                    implementation_cost=0.0,
                    affected_equipment=[equipment_id],
                    suggested_time=f"{optimal_info['optimal_hour']}:00 - {optimal_info['optimal_hour'] + 8}:00",
                    required_actions=['调整生产计划', '将设备任务移至建议时段']
                )
                
                recommendations.append(recommendation)
                self._recommendations.append(recommendation)
                
        recommendations.sort(key=lambda r: r.estimated_savings_rmb, reverse=True)
        
        return recommendations
        
    def get_peak_warning(
        self,
        total_power: float,
        capacity_limit_kw: float = 1000.0
    ) -> Optional[Dict[str, Any]]:
        utilization = total_power / capacity_limit_kw
        
        if utilization > 0.9:
            return {
                'warning_level': 'critical',
                'message': f"功率接近容量上限！当前: {total_power:.1f}kW, 容量: {capacity_limit_kw}kW",
                'utilization': utilization,
                'current_power': total_power,
                'capacity_limit': capacity_limit_kw
            }
        elif utilization > 0.75:
            return {
                'warning_level': 'warning',
                'message': f"功率较高，请注意监控。当前: {total_power:.1f}kW",
                'utilization': utilization,
                'current_power': total_power,
                'capacity_limit': capacity_limit_kw
            }
            
        return None
        
    def get_recommendations(self, limit: int = 10) -> List[OptimizationRecommendation]:
        return list(self._recommendations)[-limit:]


class EnergyHeatmapSystem:
    def __init__(
        self,
        grid_rows: int = 10,
        grid_cols: int = 15,
        capacity_limit_kw: float = 1000.0
    ):
        self.collector = EnergyDataCollector()
        self.heatmap_generator = HeatmapGenerator(grid_rows, grid_cols)
        self.optimizer = EnergyOptimizer()
        
        self.capacity_limit_kw = capacity_limit_kw
        
        self._equipment_configs: Dict[str, Dict[str, Any]] = {}
        
        self.event_bus = get_event_bus()
        
    def initialize_standard_equipment(self):
        standard_equipment = [
            {
                'id': 'pump_01',
                'name': '主给水泵',
                'rated_power': 75.0,
                'position': (3, 5),
                'can_shift': True,
                'is_critical': False
            },
            {
                'id': 'pump_02',
                'name': '备用给水泵',
                'rated_power': 75.0,
                'position': (3, 7),
                'can_shift': True,
                'is_critical': False
            },
            {
                'id': 'compressor_01',
                'name': '空气压缩机',
                'rated_power': 110.0,
                'position': (5, 3),
                'can_shift': True,
                'is_critical': False
            },
            {
                'id': 'mixer_01',
                'name': '搅拌器A',
                'rated_power': 45.0,
                'position': (6, 8),
                'can_shift': True,
                'is_critical': False
            },
            {
                'id': 'mixer_02',
                'name': '搅拌器B',
                'rated_power': 45.0,
                'position': (6, 10),
                'can_shift': True,
                'is_critical': False
            },
            {
                'id': 'heater_01',
                'name': '电加热器',
                'rated_power': 200.0,
                'position': (4, 12),
                'can_shift': True,
                'is_critical': False
            },
            {
                'id': 'fan_01',
                'name': '通风风机',
                'rated_power': 30.0,
                'position': (2, 2),
                'can_shift': False,
                'is_critical': True
            },
            {
                'id': 'cooling_01',
                'name': '冷却系统',
                'rated_power': 90.0,
                'position': (8, 5),
                'can_shift': False,
                'is_critical': True
            },
        ]
        
        for eq in standard_equipment:
            self.add_equipment(
                equipment_id=eq['id'],
                name=eq['name'],
                rated_power_kw=eq['rated_power'],
                position_row=eq['position'][0],
                position_col=eq['position'][1],
                can_shift=eq['can_shift'],
                is_critical=eq['is_critical']
            )
            
        print(f"已初始化 {len(standard_equipment)} 个标准设备")
        
    def add_equipment(
        self,
        equipment_id: str,
        name: str,
        rated_power_kw: float,
        position_row: int,
        position_col: int,
        can_shift: bool = True,
        is_critical: bool = False
    ):
        self.collector.add_equipment(equipment_id, name, rated_power_kw)
        
        self.heatmap_generator.set_equipment_position(equipment_id, position_row, position_col)
        
        profile = EquipmentEnergyProfile(
            equipment_id=equipment_id,
            name=name,
            rated_power_kw=rated_power_kw,
            can_shift=can_shift,
            is_critical=is_critical
        )
        self.optimizer.add_equipment_profile(profile)
        
        self._equipment_configs[equipment_id] = {
            'name': name,
            'rated_power': rated_power_kw,
            'position': (position_row, position_col)
        }
        
    def record_simulation_data(self):
        now = datetime.now()
        hour = now.hour
        
        base_load = 0.3
        
        if (8 <= hour < 12) or (13 <= hour < 17):
            base_load = 0.8
        elif 18 <= hour < 22:
            base_load = 0.6
        else:
            base_load = 0.2
            
        equipment_powers = {}
        equipment_temperatures = {}
        
        for equipment_id, config in self._equipment_configs.items():
            rated_power = config['rated_power']
            
            random_factor = 0.8 + np.random.random() * 0.4
            
            profile = self.optimizer._equipment_profiles.get(equipment_id)
            if profile and not profile.is_critical and base_load < 0.5:
                load_factor = base_load * (0.5 + np.random.random() * 0.5)
            else:
                load_factor = base_load * (0.9 + np.random.random() * 0.2)
                
            actual_power = rated_power * load_factor * random_factor
            actual_current = (actual_power * 1000) / (380 * np.sqrt(3) * 0.85)
            
            base_temp = 25 + rated_power / 10
            temp_variation = np.random.random() * 10 - 5
            actual_temp = base_temp + temp_variation + load_factor * 20
            
            self.collector.record_data(
                equipment_id=equipment_id,
                current_a=actual_current,
                voltage_v=380.0,
                temperature_c=actual_temp,
                humidity_rh=50 + np.random.random() * 20 - 10,
                vibration_level=load_factor * 0.5
            )
            
            equipment_powers[equipment_id] = actual_power
            equipment_temperatures[equipment_id] = actual_temp
            
        self.heatmap_generator.update_heatmap(equipment_powers, equipment_temperatures)
        
        return equipment_powers, equipment_temperatures
        
    def get_status(self) -> Dict[str, Any]:
        total_power = self.collector.get_total_power()
        
        recommendations = self.optimizer.generate_recommendations(
            {eq: self.heatmap_generator._cells[0].power_density 
             for eq in self._equipment_configs}
        )
        
        peak_warning = self.optimizer.get_peak_warning(total_power, self.capacity_limit_kw)
        
        hottest_cells = self.heatmap_generator.get_hottest_cells(5)
        
        return {
            'total_power_kw': total_power,
            'capacity_limit_kw': self.capacity_limit_kw,
            'utilization': total_power / self.capacity_limit_kw,
            'equipment_count': len(self._equipment_configs),
            'recommendations_count': len(recommendations),
            'has_peak_warning': peak_warning is not None,
            'peak_warning': peak_warning,
            'hottest_areas': [
                {
                    'row': c.row,
                    'col': c.col,
                    'power_density': c.power_density,
                    'equipment_ids': c.equipment_ids
                }
                for c in hottest_cells
            ]
        }
        
    def get_heatmap_image(self, width: int = 800, height: int = 600) -> np.ndarray:
        return self.heatmap_generator.generate_heatmap_image(width, height)
        
    def get_optimization_recommendations(self) -> List[OptimizationRecommendation]:
        equipment_powers = {}
        
        for cell in self.heatmap_generator._cells:
            for eq_id in cell.equipment_ids:
                if eq_id not in equipment_powers:
                    equipment_powers[eq_id] = cell.power_density
                    
        return self.optimizer.generate_recommendations(equipment_powers)
        
    def get_equipment_statistics(self, equipment_id: str, hours: int = 24) -> Dict[str, Any]:
        return self.collector.get_statistics(equipment_id, hours)
