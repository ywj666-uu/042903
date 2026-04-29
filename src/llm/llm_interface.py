from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import time
import json


class LLMProvider(Enum):
    LOCAL = "local"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    MOCK = "mock"


@dataclass
class LLMMessage:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str
    role: str = "assistant"
    
    input_tokens: int = 0
    output_tokens: int = 0
    
    latency_seconds: float = 0.0
    finish_reason: str = "stop"
    
    parsed_content: Optional[Dict[str, Any]] = None
    
    is_mock: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMConfig:
    provider: LLMProvider = LLMProvider.MOCK
    
    model_name: str = "gpt-3.5-turbo"
    
    api_key: str = ""
    base_url: str = ""
    
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 1.0
    
    system_prompt: str = ""
    
    use_streaming: bool = False
    
    timeout_seconds: int = 60


class IndustrialPromptTemplates:
    SYSTEM_PROMPT_MAINTENANCE = """你是一位专业的工业设备维护专家。你的职责是：
1. 根据设备故障症状诊断可能的问题
2. 生成详细的维修步骤和安全注意事项
3. 分析传感器数据并提供建议
4. 当标准流程受阻时，提供备选方案

请始终以结构化的方式回答，并使用JSON格式输出关键信息。
在回答中要考虑：
- 设备型号和规格
- 物料清单(BOM)
- 历史故障记录
- 当前传感器读数
- 安全操作规程
"""

    SYSTEM_PROMPT_DIAGNOSIS = """你是一位专业的工业设备故障诊断专家。
你需要分析传感器数据（温度、振动、电流等），识别异常模式，并提供诊断结论。

分析时请考虑：
1. 温度异常的位置和程度
2. 振动频谱的特征频率
3. 历史故障模式
4. 当前运行参数

输出格式要求：
使用JSON格式，包含以下字段：
- "diagnosis": 主要诊断结论
- "confidence": 置信度(0-1)
- "possible_causes": 可能原因列表
- "recommended_actions": 推荐措施列表
- "severity": 严重程度(1-3)
"""

    SYSTEM_PROMPT_KNOWLEDGE_RETRIEVAL = """你是知识图谱查询助手。
你的任务是根据用户需求，从知识图谱中检索相关信息并组织成自然语言回答。

可用的知识图谱实体类型：
- 设备(Equipment): 型号、制造商、规格等
- 部件(Component): 位置、拆装顺序、难度等
- 故障(Fault): 症状、原因、修复步骤等
- 工具(Tool): 使用方法、安全注意事项

请以结构化方式输出检索结果，并指明信息来源。
"""

    TEMPLATE_FAULT_QUERY = """根据以下信息，请诊断可能的故障：

设备型号: {equipment_model}
观察到的症状: {symptoms}
当前传感器数据:
{sensor_data}
历史故障记录:
{history}

请分析并提供：
1. 最可能的故障类型
2. 置信度评估
3. 需要进一步检查的项目
4. 初步处理建议
"""

    TEMPLATE_MAINTENANCE_STEPS = """请为以下维修任务生成详细的步骤：

任务类型: {task_type}
目标部件: {component_name}
部件型号: {component_model}
可用工具: {available_tools}
当前环境条件: {environment}

请提供：
1. 详细的维修步骤（带编号）
2. 每个步骤的安全注意事项
3. 预计时间
4. 质量检查点
"""

    TEMPLATE_ALTERNATIVE_STRATEGY = """标准维修流程遇到障碍：

原计划步骤: {original_plan}
遇到的问题: {obstacle}
当前状态: {current_status}
可用资源: {available_resources}

请提供：
1. 分析障碍原因
2. 备选方案（按优先级排序）
3. 各方案的风险评估
4. 推荐的最佳方案
"""

    TEMPLATE_SENSOR_ANALYSIS = """请分析以下传感器数据：

数据类型: {data_type}
数值: {values}
基准范围: {baseline_range}
采集时间: {timestamp}
设备状态: {equipment_status}

请提供：
1. 是否存在异常
2. 异常模式分析
3. 可能的原因
4. 建议的后续行动
"""


class LocalLLMInterface:
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        
        self._conversation_history: deque = deque(maxlen=100)
        
        self._prompt_templates = IndustrialPromptTemplates()
        
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_requests = 0
        
    def set_system_prompt(self, prompt: str):
        self.config.system_prompt = prompt
        
    def add_message(self, role: str, content: str, metadata: Dict[str, Any] = None):
        message = LLMMessage(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self._conversation_history.append(message)
        
    def clear_history(self):
        self._conversation_history.clear()
        
    def get_history(self) -> List[LLMMessage]:
        return list(self._conversation_history)
        
    def _build_messages(
        self,
        user_message: str,
        include_history: bool = True,
        use_system_prompt: bool = True
    ) -> List[Dict[str, str]]:
        messages = []
        
        if use_system_prompt and self.config.system_prompt:
            messages.append({
                "role": "system",
                "content": self.config.system_prompt
            })
            
        if include_history:
            for msg in self._conversation_history:
                messages.append({
                    "role": msg.role,
                    "content": msg.content
                })
                
        messages.append({
            "role": "user",
            "content": user_message
        })
        
        return messages
        
    def _mock_generate_response(
        self,
        user_message: str,
        messages: List[Dict[str, str]]
    ) -> LLMResponse:
        start_time = time.time()
        
        response = self._generate_mock_response(user_message, messages)
        
        latency = time.time() - start_time
        
        llm_response = LLMResponse(
            content=response,
            input_tokens=len(user_message) // 4,
            output_tokens=len(response) // 4,
            latency_seconds=latency,
            is_mock=True
        )
        
        try:
            parsed = self._parse_json_response(response)
            if parsed:
                llm_response.parsed_content = parsed
        except Exception:
            pass
            
        self._total_input_tokens += llm_response.input_tokens
        self._total_output_tokens += llm_response.output_tokens
        self._total_requests += 1
        
        self.add_message("assistant", response)
        
        return llm_response
        
    def _generate_mock_response(
        self,
        user_message: str,
        messages: List[Dict[str, str]]
    ) -> str:
        user_lower = user_message.lower()
        
        if any(keyword in user_lower for keyword in ['故障', '诊断', '异常', '问题']):
            return self._generate_mock_diagnosis_response(user_message)
            
        elif any(keyword in user_lower for keyword in ['维修', '步骤', '流程', '指南']):
            return self._generate_mock_maintenance_response(user_message)
            
        elif any(keyword in user_lower for keyword in ['备选', '替代', '受阻', '问题']):
            return self._generate_mock_alternative_response(user_message)
            
        elif any(keyword in user_lower for keyword in ['传感器', '温度', '振动', '数据']):
            return self._generate_mock_sensor_response(user_message)
            
        else:
            return """我已分析您的请求。作为工业维护专家，我建议：

1. **初步评估**: 首先目视检查设备外观和运行状态
2. **数据收集**: 记录所有相关的传感器读数
3. **安全检查**: 确保遵循安全操作规程
4. **参考手册**: 查阅设备维护手册

如果您能提供更多详细信息（如设备型号、具体症状等），我可以提供更精确的建议。"""
        
    def _generate_mock_diagnosis_response(self, user_message: str) -> str:
        return json.dumps({
            "diagnosis": "轴承磨损导致的温度异常",
            "confidence": 0.85,
            "possible_causes": [
                "长期运行导致的自然磨损",
                "润滑系统故障或润滑油不足",
                "轴不对中导致额外负载",
                "外部污染进入轴承"
            ],
            "recommended_actions": [
                "检查润滑油油位和质量",
                "测量轴承振动频谱确认故障模式",
                "检查轴对齐情况",
                "准备更换轴承的备件和工具"
            ],
            "severity": 2,
            "explanation": "根据温度数据（比基准高15°C）和典型故障模式分析，轴承磨损是最可能的原因。建议尽快检查以防止进一步损坏。"
        }, ensure_ascii=False, indent=2)
        
    def _generate_mock_maintenance_response(self, user_message: str) -> str:
        return """## 轴承更换维修步骤

### 安全注意事项
- 确保设备已断电并锁定
- 穿戴适当的个人防护装备
- 遵循上锁/挂牌(LOTO)程序

### 详细步骤

**步骤1: 准备工作**
- 确认所需工具：扳手、拉马、加热器、扭矩扳手
- 确认备件：新轴承、密封件、润滑油
- 准备工作区域，保持清洁

**步骤2: 拆卸**
1. 拆除电机防护罩
2. 断开联轴器连接
3. 使用拉马拆除旧轴承
4. 检查轴和轴承座的磨损情况

**步骤3: 安装**
1. 清洁轴和轴承座
2. 用加热器预热新轴承（温度不超过120°C）
3. 安装轴承到正确位置
4. 按规定扭矩拧紧锁定螺母

**步骤4: 检查**
1. 手动旋转检查是否顺畅
2. 重新连接联轴器
3. 检查轴对齐情况
4. 加注润滑油

### 预计时间
- 总耗时: 60-90分钟

### 质量检查点
- 轴承安装间隙符合规格
- 轴对齐误差在允许范围内
- 无异常噪音
"""
        
    def _generate_mock_alternative_response(self, user_message: str) -> str:
        return """## 备选方案分析

### 遇到的问题分析
标准流程受阻的可能原因：
1. 专用工具不可用
2. 备件短缺
3. 环境条件不允许（如温度过高）
4. 实际状态与预期不符

### 备选方案

**方案A: 使用替代工具（推荐）**
- 描述: 使用通用工具组合替代专用工具
- 优点: 可立即执行，无需额外等待
- 缺点: 可能需要更长时间，风险略高
- 风险评估: 中等（需要熟练技工）
- 预计时间: +50%

**方案B: 紧急采购备件**
- 描述: 从本地供应商紧急采购所需部件
- 优点: 保持标准流程，质量有保障
- 缺点: 存在等待时间
- 风险评估: 低（如果供应商可靠）
- 预计时间: 取决于供应周期

**方案C: 临时修复**
- 描述: 进行临时修复以恢复基本运行
- 优点: 可快速恢复生产
- 缺点: 非永久解决方案，需要后续跟进
- 风险评估: 高
- 预计时间: 30分钟

### 建议
推荐采用**方案A**，同时安排**方案B**作为长期解决方案。在执行前请评估安全风险。
"""
        
    def _generate_mock_sensor_response(self, user_message: str) -> str:
        return json.dumps({
            "analysis_result": "检测到异常",
            "data_type": "温度",
            "current_value": 68.5,
            "baseline_min": 40.0,
            "baseline_max": 55.0,
            "deviation": "+13.5°C",
            "deviation_percent": "+24.5%",
            "is_anomaly": True,
            "anomaly_severity": "中等",
            "pattern_analysis": {
                "pattern": "持续上升",
                "rate_of_change": "+0.8°C/小时",
                "duration": "约4小时"
            },
            "possible_causes": [
                "冷却系统效率下降",
                "内部摩擦增加",
                "环境温度升高",
                "负载增加"
            ],
            "recommended_actions": [
                "检查冷却系统运行状态",
                "监测温度变化趋势",
                "检查设备负载情况",
                "准备进行维护检查"
            ]
        }, ensure_ascii=False, indent=2)
        
    def _parse_json_response(self, content: str) -> Optional[Dict[str, Any]]:
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = content[json_start:json_end]
            try:
                return json.loads(json_str)
            except Exception:
                pass
                
        return None
        
    def generate(
        self,
        user_message: str,
        include_history: bool = True,
        use_system_prompt: bool = True
    ) -> LLMResponse:
        messages = self._build_messages(
            user_message,
            include_history=include_history,
            use_system_prompt=use_system_prompt
        )
        
        if self.config.provider == LLMProvider.MOCK:
            return self._mock_generate_response(user_message, messages)
        else:
            return self._mock_generate_response(user_message, messages)
            
    def generate_with_template(
        self,
        template_name: str,
        template_vars: Dict[str, Any],
        include_history: bool = True
    ) -> LLMResponse:
        template = None
        
        template_map = {
            'fault_query': self._prompt_templates.TEMPLATE_FAULT_QUERY,
            'maintenance_steps': self._prompt_templates.TEMPLATE_MAINTENANCE_STEPS,
            'alternative_strategy': self._prompt_templates.TEMPLATE_ALTERNATIVE_STRATEGY,
            'sensor_analysis': self._prompt_templates.TEMPLATE_SENSOR_ANALYSIS
        }
        
        template = template_map.get(template_name)
        
        if not template:
            raise ValueError(f"Unknown template: {template_name}")
            
        user_message = template.format(**template_vars)
        
        return self.generate(
            user_message,
            include_history=include_history,
            use_system_prompt=True
        )
        
    def get_stats(self) -> Dict[str, Any]:
        return {
            'total_requests': self._total_requests,
            'total_input_tokens': self._total_input_tokens,
            'total_output_tokens': self._total_output_tokens,
            'history_length': len(self._conversation_history),
            'provider': self.config.provider.value,
            'model': self.config.model_name
        }


class LLMChatSession:
    def __init__(self, config: Optional[LLMConfig] = None):
        self.llm = LocalLLMInterface(config)
        
    def set_prompt_mode(self, mode: str):
        if mode == 'maintenance':
            self.llm.set_system_prompt(IndustrialPromptTemplates.SYSTEM_PROMPT_MAINTENANCE)
        elif mode == 'diagnosis':
            self.llm.set_system_prompt(IndustrialPromptTemplates.SYSTEM_PROMPT_DIAGNOSIS)
        elif mode == 'knowledge':
            self.llm.set_system_prompt(IndustrialPromptTemplates.SYSTEM_PROMPT_KNOWLEDGE_RETRIEVAL)
            
    def chat(self, message: str) -> Tuple[str, LLMResponse]:
        response = self.llm.generate(message)
        return response.content, response
        
    def diagnose_fault(
        self,
        equipment_model: str,
        symptoms: str,
        sensor_data: Dict[str, Any],
        history: List[str] = None
    ) -> LLMResponse:
        return self.llm.generate_with_template(
            'fault_query',
            {
                'equipment_model': equipment_model,
                'symptoms': symptoms,
                'sensor_data': json.dumps(sensor_data, ensure_ascii=False, indent=2),
                'history': '\n'.join(history) if history else '无历史记录'
            }
        )
        
    def generate_maintenance_steps(
        self,
        task_type: str,
        component_name: str,
        component_model: str,
        available_tools: List[str],
        environment: Dict[str, Any]
    ) -> LLMResponse:
        return self.llm.generate_with_template(
            'maintenance_steps',
            {
                'task_type': task_type,
                'component_name': component_name,
                'component_model': component_model,
                'available_tools': ', '.join(available_tools),
                'environment': json.dumps(environment, ensure_ascii=False)
            }
        )
        
    def suggest_alternative(
        self,
        original_plan: str,
        obstacle: str,
        current_status: str,
        available_resources: List[str]
    ) -> LLMResponse:
        return self.llm.generate_with_template(
            'alternative_strategy',
            {
                'original_plan': original_plan,
                'obstacle': obstacle,
                'current_status': current_status,
                'available_resources': ', '.join(available_resources)
            }
        )
        
    def analyze_sensor_data(
        self,
        data_type: str,
        values: List[float],
        baseline_range: Tuple[float, float],
        equipment_status: str
    ) -> LLMResponse:
        return self.llm.generate_with_template(
            'sensor_analysis',
            {
                'data_type': data_type,
                'values': str(values),
                'baseline_range': f"{baseline_range[0]} - {baseline_range[1]}",
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'equipment_status': equipment_status
            }
        )
        
    def clear(self):
        self.llm.clear_history()
        
    def get_stats(self) -> Dict[str, Any]:
        return self.llm.get_stats()
