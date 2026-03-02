"""
ReAct Agent 实现示例

ReAct = Reasoning + Acting
交替进行推理和行动，形成思维链
"""

import re
from typing import Dict, List, Callable, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class AgentAction:
    """Agent行动"""
    tool: str
    tool_input: str
    log: str


@dataclass
class AgentFinish:
    """Agent完成"""
    output: str
    log: str


# ============ 工具定义 ============

class Tool(ABC):
    """工具基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称"""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述"""
        pass

    @abstractmethod
    def run(self, input: str) -> str:
        """执行工具"""
        pass


class SearchTool(Tool):
    """模拟搜索工具"""

    @property
    def name(self) -> str:
        return "search"

    @property
    def description(self) -> str:
        return "搜索互联网获取信息。输入应该是搜索查询。"

    def run(self, input: str) -> str:
        # 模拟搜索结果
        return f"搜索'{input}'的结果：这是一些关于{input}的模拟搜索结果。"


class CalculatorTool(Tool):
    """计算器工具"""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "计算数学表达式。输入应该是有效的数学表达式。"

    def run(self, input: str) -> str:
        try:
            # 安全地计算表达式
            result = eval(input, {"__builtins__": {}}, {})
            return f"计算结果：{result}"
        except Exception as e:
            return f"计算错误：{str(e)}"


class WeatherTool(Tool):
    """模拟天气工具"""

    @property
    def name(self) -> str:
        return "weather"

    @property
    def description(self) -> str:
        return "获取指定城市的天气信息。输入应该是城市名称。"

    def run(self, input: str) -> str:
        # 模拟天气数据
        return f"{input}的天气：晴天，温度25°C，湿度60%"


# ============ ReAct Agent ============

class ReActAgent:
    """
    ReAct Agent实现

    使用Thought-Action-Observation循环
    """

    REACT_PROMPT = """回答以下问题，你可以使用以下工具：

{tools}

严格使用以下格式：

Question: 需要回答的问题
Thought: 思考下一步应该做什么
Action: 要使用的工具名称，必须是[{tool_names}]之一
Action Input: 工具的输入
Observation: 工具返回的结果
... (可以重复Thought/Action/Action Input/Observation)
Thought: 我现在知道最终答案了
Final Answer: 最终答案

开始！

Question: {question}
Thought:"""

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        tools: List[Tool],
        max_iterations: int = 10,
        verbose: bool = True
    ):
        """
        Args:
            llm_fn: LLM调用函数
            tools: 可用工具列表
            max_iterations: 最大迭代次数
            verbose: 是否打印详细信息
        """
        self.llm_fn = llm_fn
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations
        self.verbose = verbose

    def run(self, question: str) -> str:
        """执行Agent"""
        # 构建初始prompt
        prompt = self._build_prompt(question)

        if self.verbose:
            print("=" * 50)
            print("ReAct Agent 开始执行")
            print("=" * 50)
            print(f"\n问题：{question}\n")

        # 迭代执行
        for i in range(self.max_iterations):
            if self.verbose:
                print(f"\n--- 迭代 {i+1} ---")

            # 调用LLM
            response = self.llm_fn(prompt)

            if self.verbose:
                print(f"LLM响应：\n{response}")

            # 检查是否完成
            if "Final Answer:" in response:
                final_answer = self._extract_final_answer(response)
                if self.verbose:
                    print(f"\n最终答案：{final_answer}")
                return final_answer

            # 解析Action
            action = self._parse_action(response)

            if action is None:
                # 无法解析，继续让LLM思考
                prompt += response + "\nThought:"
                continue

            # 执行工具
            observation = self._execute_tool(action)

            if self.verbose:
                print(f"\n工具：{action.tool}")
                print(f"输入：{action.tool_input}")
                print(f"观察：{observation}")

            # 更新prompt
            prompt += f"{response}\nObservation: {observation}\nThought:"

        return "达到最大迭代次数，无法完成任务"

    def _build_prompt(self, question: str) -> str:
        """构建初始prompt"""
        tool_descriptions = "\n".join([
            f"- {name}: {tool.description}"
            for name, tool in self.tools.items()
        ])
        tool_names = ", ".join(self.tools.keys())

        return self.REACT_PROMPT.format(
            tools=tool_descriptions,
            tool_names=tool_names,
            question=question
        )

    def _parse_action(self, response: str) -> Optional[AgentAction]:
        """解析LLM响应中的Action"""
        # 匹配Action和Action Input
        action_match = re.search(
            r"Action:\s*(\w+)\s*\nAction Input:\s*(.+?)(?=\n|$)",
            response,
            re.DOTALL
        )

        if action_match:
            return AgentAction(
                tool=action_match.group(1).strip(),
                tool_input=action_match.group(2).strip(),
                log=response
            )
        return None

    def _execute_tool(self, action: AgentAction) -> str:
        """执行工具"""
        if action.tool not in self.tools:
            return f"错误：工具'{action.tool}'不存在"

        try:
            return self.tools[action.tool].run(action.tool_input)
        except Exception as e:
            return f"错误：{str(e)}"

    def _extract_final_answer(self, response: str) -> str:
        """提取最终答案"""
        match = re.search(r"Final Answer:\s*(.+?)(?:\n|$)", response, re.DOTALL)
        if match:
            return match.group(1).strip()
        return response


# ============ 带记忆的Agent ============

class ConversationalAgent:
    """带对话历史的Agent"""

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        tools: List[Tool],
        memory_size: int = 10
    ):
        self.react_agent = ReActAgent(llm_fn, tools, verbose=False)
        self.conversation_history: List[Dict[str, str]] = []
        self.memory_size = memory_size

    def chat(self, user_input: str) -> str:
        """对话接口"""
        # 构建带历史的问题
        context = self._build_context()
        enhanced_question = f"{context}\n当前问题：{user_input}"

        # 执行Agent
        response = self.react_agent.run(enhanced_question)

        # 更新历史
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": response
        })

        # 保持历史长度
        if len(self.conversation_history) > self.memory_size * 2:
            self.conversation_history = self.conversation_history[-self.memory_size * 2:]

        return response

    def _build_context(self) -> str:
        """构建对话上下文"""
        if not self.conversation_history:
            return ""

        context_parts = ["对话历史："]
        for msg in self.conversation_history[-6:]:  # 最近3轮
            role = "用户" if msg["role"] == "user" else "助手"
            context_parts.append(f"{role}：{msg['content']}")

        return "\n".join(context_parts)


# ============ 简单的计划执行Agent ============

class PlanAndExecuteAgent:
    """
    计划-执行Agent

    先制定计划，再逐步执行
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        tools: List[Tool]
    ):
        self.llm_fn = llm_fn
        self.tools = {tool.name: tool for tool in tools}

    def run(self, task: str) -> str:
        """执行任务"""
        # 1. 规划
        plan = self._create_plan(task)
        print(f"计划：\n{plan}\n")

        # 2. 逐步执行
        results = []
        steps = self._parse_plan(plan)

        for i, step in enumerate(steps):
            print(f"执行步骤 {i+1}: {step}")
            result = self._execute_step(step)
            results.append(result)
            print(f"结果: {result}\n")

        # 3. 综合结果
        final_answer = self._synthesize(task, results)
        return final_answer

    def _create_plan(self, task: str) -> str:
        """创建执行计划"""
        prompt = f"""为以下任务创建一个详细的执行计划：

任务：{task}

可用工具：
{self._format_tools()}

请列出需要执行的步骤，每步一行，格式为：
1. [步骤描述]
2. [步骤描述]
...

计划："""
        return self.llm_fn(prompt)

    def _parse_plan(self, plan: str) -> List[str]:
        """解析计划为步骤列表"""
        lines = plan.strip().split('\n')
        steps = []
        for line in lines:
            # 匹配数字开头的步骤
            match = re.match(r'^\d+\.\s*(.+)$', line.strip())
            if match:
                steps.append(match.group(1))
        return steps

    def _execute_step(self, step: str) -> str:
        """执行单个步骤"""
        # 判断需要使用哪个工具
        prompt = f"""根据以下步骤，决定使用哪个工具：

步骤：{step}

可用工具：
{self._format_tools()}

请回答工具名称和输入，格式：
Tool: [工具名]
Input: [输入]"""

        response = self.llm_fn(prompt)

        # 解析工具调用
        tool_match = re.search(r'Tool:\s*(\w+)', response)
        input_match = re.search(r'Input:\s*(.+)', response)

        if tool_match and input_match:
            tool_name = tool_match.group(1)
            tool_input = input_match.group(1)

            if tool_name in self.tools:
                return self.tools[tool_name].run(tool_input)

        return f"无法执行步骤：{step}"

    def _synthesize(self, task: str, results: List[str]) -> str:
        """综合结果生成最终答案"""
        results_text = "\n".join([f"- {r}" for r in results])
        prompt = f"""根据以下执行结果，回答原始任务：

任务：{task}

执行结果：
{results_text}

最终答案："""
        return self.llm_fn(prompt)

    def _format_tools(self) -> str:
        """格式化工具描述"""
        return "\n".join([
            f"- {name}: {tool.description}"
            for name, tool in self.tools.items()
        ])


# ============ 测试代码 ============

if __name__ == "__main__":
    # 模拟LLM函数
    def mock_llm(prompt: str) -> str:
        """
        模拟LLM响应

        实际应用中应替换为真实的LLM API调用
        """
        # 简单的规则匹配模拟
        if "天气" in prompt:
            return """我需要查询天气信息
Action: weather
Action Input: 北京"""
        elif "计算" in prompt or "数学" in prompt:
            return """我需要进行数学计算
Action: calculator
Action Input: 2 + 2"""
        elif "搜索" in prompt:
            return """我需要搜索相关信息
Action: search
Action Input: Python编程"""
        elif "Observation:" in prompt:
            # 有了观察结果，给出最终答案
            return """基于上述信息，我可以回答问题了
Thought: 我现在知道最终答案了
Final Answer: 根据查询结果，这是我的回答。"""
        else:
            return """Thought: 我现在知道最终答案了
Final Answer: 这是一个模拟的回答。"""

    # 创建工具
    tools = [
        SearchTool(),
        CalculatorTool(),
        WeatherTool(),
    ]

    # 创建Agent
    agent = ReActAgent(
        llm_fn=mock_llm,
        tools=tools,
        max_iterations=5,
        verbose=True
    )

    # 测试
    print("\n" + "=" * 50)
    print("测试1：天气查询")
    print("=" * 50)
    result = agent.run("北京今天天气怎么样？")
    print(f"\n结果：{result}")

    print("\n" + "=" * 50)
    print("测试2：数学计算")
    print("=" * 50)
    agent2 = ReActAgent(
        llm_fn=mock_llm,
        tools=tools,
        max_iterations=5,
        verbose=True
    )
    result = agent2.run("请计算2+2等于多少？")
    print(f"\n结果：{result}")

    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)
