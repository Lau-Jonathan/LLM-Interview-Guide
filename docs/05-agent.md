# Agent 系统详解

## 目录
- [1. Agent基础](#1-agent基础)
- [2. 规划与推理](#2-规划与推理)
- [3. 工具调用](#3-工具调用)
- [4. 记忆系统](#4-记忆系统)
- [5. MCP协议](#5-mcp协议)
- [6. Multi-Agent](#6-multi-agent)
- [7. Agent框架](#7-agent框架)
- [8. 实战案例](#8-实战案例)

---

## 1. Agent基础

### Q1: 什么是LLM Agent？与普通LLM有什么区别？

**答案：**

**LLM Agent = LLM + 感知 + 规划 + 行动 + 记忆**

```
┌─────────────────────────────────────────────────────────────┐
│                      LLM Agent 架构                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│                      ┌─────────────┐                        │
│                      │   LLM Core  │                        │
│                      │   (大脑)     │                        │
│                      └──────┬──────┘                        │
│                             │                               │
│         ┌───────────────────┼───────────────────┐           │
│         │                   │                   │           │
│         ▼                   ▼                   ▼           │
│   ┌──────────┐       ┌──────────┐       ┌──────────┐       │
│   │ Planning │       │  Memory  │       │  Tools   │       │
│   │  (规划)   │       │  (记忆)   │       │  (工具)   │       │
│   └──────────┘       └──────────┘       └──────────┘       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**普通LLM vs Agent：**

| 特性 | 普通LLM | LLM Agent |
|------|--------|-----------|
| 交互方式 | 单轮问答 | 多轮自主交互 |
| 能力边界 | 仅文本生成 | 可执行操作 |
| 环境感知 | 无 | 感知环境状态 |
| 记忆 | 仅上下文窗口 | 长期/短期记忆 |
| 规划 | 无 | 可分解任务 |
| 工具使用 | 无 | 可调用外部工具 |

**Agent核心能力：**
1. **感知（Perception）**：理解环境和用户输入
2. **规划（Planning）**：分解任务，制定计划
3. **行动（Action）**：执行工具调用
4. **记忆（Memory）**：存储和检索历史信息
5. **反思（Reflection）**：评估和改进自身行为

### Q2: Agent的核心组件有哪些？

**答案：**

```python
class Agent:
    def __init__(self):
        # 1. 大脑：LLM
        self.llm = LLM()

        # 2. 规划器：任务分解和执行计划
        self.planner = Planner()

        # 3. 记忆系统
        self.short_term_memory = []  # 对话历史
        self.long_term_memory = VectorDB()  # 持久化存储

        # 4. 工具集
        self.tools = {
            "search": SearchTool(),
            "calculator": Calculator(),
            "code_executor": CodeExecutor(),
        }

        # 5. 执行器
        self.executor = ToolExecutor(self.tools)

    def run(self, task):
        # 感知
        context = self.perceive(task)

        # 规划
        plan = self.planner.plan(task, context)

        # 执行循环
        for step in plan:
            # 行动
            action = self.decide_action(step)
            result = self.executor.execute(action)

            # 更新记忆
            self.update_memory(action, result)

            # 反思
            if self.should_replan(result):
                plan = self.replan()

        return self.generate_response()
```

### Q3: Agent的工作流程是什么？

**答案：**

**典型的Agent执行循环：**

```
┌──────────────────────────────────────────────────────────────┐
│                    Agent 执行循环                             │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│    用户任务 ─────▶ 理解任务 ─────▶ 分解子任务                  │
│                                        │                     │
│                                        ▼                     │
│                              ┌─────────────────┐             │
│                              │   执行循环       │◀────┐      │
│                              │                 │     │      │
│                              │  思考(Think)    │     │      │
│                              │      │         │     │      │
│                              │      ▼         │     │      │
│                              │  行动(Act)     │     │      │
│                              │      │         │     │      │
│                              │      ▼         │     │      │
│                              │  观察(Observe) │     │      │
│                              │      │         │     │      │
│                              │      ▼         │     │      │
│                              │  是否完成？    │─否──┘      │
│                              └───────┬────────┘             │
│                                      │是                     │
│                                      ▼                       │
│                              生成最终答案                     │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 2. 规划与推理

### Q4: 什么是ReAct框架？

**答案：**

**ReAct = Reasoning + Acting**

交替进行推理（思考）和行动，形成思维链。

**ReAct格式：**
```
Thought: 我需要搜索关于XXX的信息
Action: search
Action Input: XXX相关信息
Observation: [搜索结果]
Thought: 根据搜索结果，我了解到...还需要...
Action: search
Action Input: 更具体的信息
Observation: [搜索结果]
Thought: 现在我有足够的信息来回答了
Final Answer: ...
```

**实现示例：**
```python
REACT_PROMPT = """
回答以下问题，你可以使用以下工具：
{tools}

使用以下格式：
Question: 需要回答的问题
Thought: 思考下一步应该做什么
Action: 要使用的工具名称
Action Input: 工具的输入
Observation: 工具返回的结果
... (可以重复Thought/Action/Observation)
Thought: 我现在知道最终答案了
Final Answer: 最终答案

Question: {question}
Thought:
"""

def react_loop(question, tools, max_iterations=10):
    prompt = REACT_PROMPT.format(tools=tools, question=question)

    for i in range(max_iterations):
        response = llm.generate(prompt)

        if "Final Answer:" in response:
            return extract_final_answer(response)

        # 解析Action
        action, action_input = parse_action(response)

        # 执行工具
        observation = execute_tool(action, action_input)

        # 更新prompt
        prompt += f"\nObservation: {observation}\nThought:"

    return "达到最大迭代次数，无法完成任务"
```

### Q5: Chain-of-Thought (CoT) 的原理是什么？

**答案：**

**CoT = 让模型展示推理步骤**

**Zero-shot CoT：**
```
问题：一个房间有23个苹果，小明吃了5个，小红又放入了8个，现在有多少个苹果？

回答：让我们一步步思考：
1. 初始有23个苹果
2. 小明吃了5个：23 - 5 = 18个
3. 小红放入8个：18 + 8 = 26个
所以现在有26个苹果。
```

**Few-shot CoT：**
```
问题1：...
思考过程：...
答案：...

问题2：...
思考过程：...
答案：...

问题3：[实际问题]
思考过程：
```

**CoT变体：**

| 方法 | 说明 |
|------|------|
| CoT | 线性思维链 |
| Tree-of-Thought | 树状探索多个路径 |
| Graph-of-Thought | 图结构，允许回溯 |
| Self-Consistency | 多次采样取多数 |

### Q6: Tree-of-Thought如何实现？

**答案：**

**ToT = 探索多个推理路径，选择最优解**

```
                    问题
                      │
            ┌─────────┼─────────┐
            │         │         │
         思路A      思路B      思路C
            │         │         │
        ┌───┴───┐  ┌──┴──┐   ┌──┴──┐
        │       │  │     │   │     │
       A1      A2  B1   B2   C1   C2
        │             │
        ▼             ▼
      评估          评估
        │             │
        └──────┬──────┘
               │
           最优解
```

**实现框架：**
```python
class TreeOfThought:
    def __init__(self, llm, evaluator):
        self.llm = llm
        self.evaluator = evaluator

    def solve(self, problem, num_thoughts=3, max_depth=3):
        # 初始化根节点
        root = Node(state=problem, depth=0)
        frontier = [root]

        for depth in range(max_depth):
            new_frontier = []
            for node in frontier:
                # 生成多个思路
                thoughts = self.generate_thoughts(node.state, num_thoughts)

                for thought in thoughts:
                    # 评估思路
                    score = self.evaluator.evaluate(thought)
                    child = Node(state=thought, parent=node, score=score)
                    new_frontier.append(child)

            # 选择最优的思路继续
            frontier = self.select_best(new_frontier, k=num_thoughts)

        # 返回最优路径
        return self.get_best_solution(frontier)

    def generate_thoughts(self, state, n):
        prompt = f"基于当前状态，生成{n}个可能的下一步思路：\n{state}"
        return self.llm.generate(prompt, n=n)
```

### Q7: 如何处理复杂的多步任务？

**答案：**

**1. 任务分解（Task Decomposition）**
```python
def decompose_task(task):
    prompt = f"""
    将以下复杂任务分解为简单的子任务：

    任务：{task}

    子任务列表：
    1.
    2.
    3.
    ...
    """
    subtasks = llm.generate(prompt)
    return parse_subtasks(subtasks)
```

**2. 层级规划**
```python
class HierarchicalPlanner:
    def plan(self, task):
        # 高层规划
        high_level_plan = self.create_high_level_plan(task)

        # 细化每个步骤
        detailed_plan = []
        for step in high_level_plan:
            substeps = self.refine_step(step)
            detailed_plan.extend(substeps)

        return detailed_plan
```

**3. 自适应规划**
```python
def adaptive_execution(task, plan):
    results = []
    for i, step in enumerate(plan):
        result = execute_step(step)
        results.append(result)

        # 检查是否需要重新规划
        if not is_successful(result):
            # 重新规划剩余步骤
            remaining_task = get_remaining_task(task, results)
            new_plan = replan(remaining_task)
            plan = plan[:i+1] + new_plan

    return results
```

---

## 3. 工具调用

### Q8: Function Calling是如何实现的？

**答案：**

**Function Calling = 让LLM输出结构化的函数调用**

**工作流程：**
```
用户输入 → LLM分析 → 输出函数调用JSON → 执行函数 → 返回结果 → LLM生成回答
```

**函数定义（OpenAI格式）：**
```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如'北京'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度单位"
                    }
                },
                "required": ["city"]
            }
        }
    }
]

# 调用
response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=tools,
    tool_choice="auto"
)

# 解析函数调用
tool_call = response.choices[0].message.tool_calls[0]
function_name = tool_call.function.name
arguments = json.loads(tool_call.function.arguments)

# 执行函数
result = get_weather(**arguments)

# 将结果返回给LLM
messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})
final_response = client.chat.completions.create(model="gpt-4", messages=messages)
```

### Q9: 如何设计好的工具Schema？

**答案：**

**设计原则：**

1. **清晰的描述**
```python
# 好的描述
"description": "在维基百科中搜索指定主题的文章摘要。返回最相关的文章标题和前200字内容。"

# 差的描述
"description": "搜索"
```

2. **合适的粒度**
```python
# 太粗（不好）
"name": "do_everything"

# 太细（不好）
"name": "click_button_1"

# 合适
"name": "search_database",
"name": "send_email",
"name": "create_file"
```

3. **完善的参数定义**
```python
{
    "name": "book_flight",
    "description": "预订机票",
    "parameters": {
        "type": "object",
        "properties": {
            "departure_city": {
                "type": "string",
                "description": "出发城市名称（中文）"
            },
            "arrival_city": {
                "type": "string",
                "description": "到达城市名称（中文）"
            },
            "departure_date": {
                "type": "string",
                "format": "date",
                "description": "出发日期，格式YYYY-MM-DD"
            },
            "passenger_count": {
                "type": "integer",
                "minimum": 1,
                "maximum": 9,
                "description": "乘客人数"
            },
            "cabin_class": {
                "type": "string",
                "enum": ["economy", "business", "first"],
                "default": "economy",
                "description": "舱位等级"
            }
        },
        "required": ["departure_city", "arrival_city", "departure_date"]
    }
}
```

### Q10: 工具调用失败如何处理？

**答案：**

**错误处理策略：**

```python
class ToolExecutor:
    def execute_with_retry(self, tool_name, params, max_retries=3):
        for attempt in range(max_retries):
            try:
                result = self.tools[tool_name].execute(params)
                return {"success": True, "result": result}
            except ToolNotFoundError:
                return {"success": False, "error": f"工具{tool_name}不存在"}
            except ValidationError as e:
                # 参数验证失败，让LLM修正
                return {
                    "success": False,
                    "error": f"参数错误：{e}",
                    "recoverable": True
                }
            except ExecutionError as e:
                if attempt < max_retries - 1:
                    continue  # 重试
                return {"success": False, "error": f"执行失败：{e}"}
            except TimeoutError:
                return {"success": False, "error": "执行超时"}

        return {"success": False, "error": "达到最大重试次数"}
```

**错误恢复流程：**
```python
def agent_loop_with_error_handling(task):
    while not task_complete:
        action = llm.decide_action(task, history)
        result = executor.execute_with_retry(action)

        if result["success"]:
            history.append({"action": action, "result": result})
        else:
            if result.get("recoverable"):
                # 让LLM根据错误信息修正
                correction_prompt = f"上次调用失败：{result['error']}，请修正参数重试"
                history.append({"error": result["error"]})
            else:
                # 不可恢复错误，尝试替代方案
                alternative = llm.find_alternative(action, result["error"])
                if alternative:
                    action = alternative
                else:
                    return f"任务失败：{result['error']}"
```

---

## 4. 记忆系统

### Q11: Agent的记忆系统如何设计？

**答案：**

**记忆类型：**

```
Agent记忆系统
├── 短期记忆（Working Memory）
│   ├── 当前对话历史
│   └── 当前任务上下文
├── 长期记忆（Long-term Memory）
│   ├── 事实记忆（语义记忆）
│   ├── 经验记忆（情景记忆）
│   └── 技能记忆（程序记忆）
└── 外部记忆
    ├── 向量数据库
    └── 知识图谱
```

**实现架构：**
```python
class AgentMemory:
    def __init__(self):
        # 短期记忆：对话历史
        self.conversation_history = []
        self.max_history = 20

        # 长期记忆：向量存储
        self.vector_store = VectorDB()

        # 实体记忆
        self.entity_memory = {}

    def add_to_short_term(self, message):
        self.conversation_history.append(message)
        # 超出限制时压缩旧记忆
        if len(self.conversation_history) > self.max_history:
            self.compress_and_archive()

    def compress_and_archive(self):
        # 压缩旧对话
        old_messages = self.conversation_history[:10]
        summary = self.llm.summarize(old_messages)

        # 存入长期记忆
        self.vector_store.add(summary)

        # 保留最近对话
        self.conversation_history = self.conversation_history[10:]

    def retrieve_relevant(self, query, k=5):
        # 从长期记忆检索相关内容
        return self.vector_store.search(query, k=k)

    def update_entity_memory(self, entities):
        for entity, info in entities.items():
            if entity in self.entity_memory:
                self.entity_memory[entity].update(info)
            else:
                self.entity_memory[entity] = info
```

### Q12: 如何管理上下文窗口限制？

**答案：**

**策略：**

**1. 滑动窗口**
```python
def sliding_window(messages, max_tokens):
    """保留最近的消息"""
    total = 0
    result = []
    for msg in reversed(messages):
        tokens = count_tokens(msg)
        if total + tokens > max_tokens:
            break
        result.insert(0, msg)
        total += tokens
    return result
```

**2. 重要性筛选**
```python
def importance_based_selection(messages, max_tokens):
    """根据重要性选择消息"""
    # 计算每条消息的重要性
    scored_messages = []
    for msg in messages:
        score = calculate_importance(msg)
        scored_messages.append((msg, score))

    # 按重要性排序
    scored_messages.sort(key=lambda x: x[1], reverse=True)

    # 选择最重要的消息
    selected = []
    total = 0
    for msg, score in scored_messages:
        tokens = count_tokens(msg)
        if total + tokens <= max_tokens:
            selected.append(msg)
            total += tokens

    # 按原始顺序排列
    return sorted(selected, key=lambda x: messages.index(x))
```

**3. 摘要压缩**
```python
def summarize_context(messages, max_tokens):
    """压缩历史对话为摘要"""
    # 保留最近的消息
    recent = messages[-5:]
    recent_tokens = sum(count_tokens(m) for m in recent)

    # 压缩较早的消息
    old_messages = messages[:-5]
    summary = llm.summarize(old_messages)

    return [{"role": "system", "content": f"对话摘要：{summary}"}] + recent
```

### Q13: 什么是Reflection机制？

**答案：**

**Reflection = Agent自我反思和改进**

```python
class ReflectiveAgent:
    def act_with_reflection(self, task):
        # 初始尝试
        result = self.execute(task)

        # 反思
        reflection = self.reflect(task, result)

        # 根据反思改进
        if reflection["needs_improvement"]:
            improved_result = self.improve(task, result, reflection)
            return improved_result

        return result

    def reflect(self, task, result):
        prompt = f"""
        任务：{task}
        执行结果：{result}

        请反思以下问题：
        1. 结果是否完全解决了任务？
        2. 有什么可以改进的地方？
        3. 是否有遗漏或错误？

        反思：
        """
        reflection = self.llm.generate(prompt)
        return self.parse_reflection(reflection)
```

**自我批评（Self-Critique）：**
```python
def self_critique(response):
    critique_prompt = f"""
    以下是一个AI助手的回答：
    {response}

    请从以下角度评估：
    1. 准确性：信息是否正确？
    2. 完整性：是否遗漏重要内容？
    3. 相关性：是否切题？
    4. 可能的改进：如何让回答更好？

    评估结果：
    """
    return llm.generate(critique_prompt)
```

---

## 5. MCP协议

### Q14: 什么是MCP（Model Context Protocol）？

**答案：**

**MCP = Anthropic提出的Agent与外部系统交互的标准协议**

```
┌─────────────────────────────────────────────────────────────┐
│                     MCP 架构                                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────────┐     ┌──────────────┐     ┌────────────┐ │
│   │   MCP Host   │────▶│  MCP Client  │────▶│ MCP Server │ │
│   │  (如Claude)   │     │   (连接器)    │     │  (服务端)   │ │
│   └──────────────┘     └──────────────┘     └────────────┘ │
│                                                     │       │
│                                              ┌──────┴─────┐ │
│                                              │            │ │
│                                          ┌───▼───┐  ┌───▼───┐
│                                          │ 工具   │  │ 资源  │
│                                          │ Tools │  │Resources
│                                          └───────┘  └───────┘
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**核心概念：**

| 概念 | 说明 |
|------|------|
| Host | 运行AI模型的应用（如Claude） |
| Client | 连接Host和Server的客户端 |
| Server | 提供工具和资源的服务端 |
| Tools | 可执行的功能 |
| Resources | 可访问的数据 |
| Prompts | 预定义的提示模板 |

### Q15: MCP与Function Calling有什么区别？

**答案：**

| 特性 | Function Calling | MCP |
|------|-----------------|-----|
| 标准化 | 各厂商不同 | 统一协议 |
| 发现机制 | 需预定义 | 动态发现 |
| 资源访问 | 仅工具调用 | 工具+资源+提示 |
| 连接方式 | API调用 | 持久连接 |
| 生态 | 各自封闭 | 开放生态 |
| 安全 | 自行实现 | 内置安全机制 |

**MCP的优势：**
1. **统一标准**：不同AI系统可共享同一套工具
2. **动态发现**：运行时发现可用工具
3. **双向通信**：服务器可主动推送更新
4. **资源管理**：除工具外还支持资源访问

### Q16: 如何实现一个MCP Server？

**答案：**

```python
# MCP Server 示例（Python）
from mcp import Server, Tool, Resource

# 创建服务器
server = Server("my-mcp-server")

# 定义工具
@server.tool()
async def search_database(query: str, limit: int = 10) -> list:
    """搜索数据库

    Args:
        query: 搜索关键词
        limit: 返回结果数量限制
    """
    results = await db.search(query, limit=limit)
    return results

@server.tool()
async def send_notification(
    user_id: str,
    message: str,
    priority: str = "normal"
) -> dict:
    """发送通知给用户

    Args:
        user_id: 用户ID
        message: 通知内容
        priority: 优先级 (low/normal/high)
    """
    result = await notification_service.send(user_id, message, priority)
    return {"success": True, "notification_id": result.id}

# 定义资源
@server.resource("user/{user_id}")
async def get_user(user_id: str) -> dict:
    """获取用户信息"""
    return await db.get_user(user_id)

@server.resource("documents/{doc_id}")
async def get_document(doc_id: str) -> str:
    """获取文档内容"""
    return await storage.get_document(doc_id)

# 运行服务器
if __name__ == "__main__":
    server.run()
```

**配置MCP Client（Claude Desktop）：**
```json
{
  "mcpServers": {
    "my-server": {
      "command": "python",
      "args": ["path/to/server.py"],
      "env": {
        "DATABASE_URL": "..."
      }
    }
  }
}
```

---

## 6. Multi-Agent

### Q17: 什么是Multi-Agent系统？

**答案：**

**Multi-Agent = 多个Agent协作完成任务**

```
┌─────────────────────────────────────────────────────────────┐
│                Multi-Agent 协作模式                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 顺序协作（Pipeline）                                    │
│     Agent A ──▶ Agent B ──▶ Agent C ──▶ 结果              │
│                                                             │
│  2. 层级协作（Hierarchical）                                │
│            ┌─────────┐                                      │
│            │ Manager │                                      │
│            └────┬────┘                                      │
│        ┌───────┼───────┐                                   │
│        ▼       ▼       ▼                                   │
│     Worker  Worker  Worker                                  │
│                                                             │
│  3. 对等协作（Peer-to-Peer）                                │
│     Agent A ◀──▶ Agent B                                   │
│        ▲            ▲                                       │
│        └────────────┘                                       │
│             ▲                                               │
│             ▼                                               │
│         Agent C                                             │
│                                                             │
│  4. 辩论协作（Debate）                                      │
│     Agent A ──论点──▶ Agent B                              │
│        ◀──反驳──                                           │
│     ... 多轮 ...                                            │
│        ──▶ 共识/裁判                                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Q18: 如何实现Multi-Agent协作？

**答案：**

**1. 层级结构实现：**
```python
class ManagerAgent:
    def __init__(self, workers):
        self.workers = workers

    def execute(self, task):
        # 分解任务
        subtasks = self.decompose(task)

        # 分配给Worker
        assignments = self.assign_tasks(subtasks)

        # 收集结果
        results = {}
        for worker, subtask in assignments.items():
            results[worker] = self.workers[worker].execute(subtask)

        # 整合结果
        return self.synthesize(results)

class WorkerAgent:
    def __init__(self, specialty):
        self.specialty = specialty

    def execute(self, task):
        # 执行专门任务
        return self.llm.generate(
            f"作为{self.specialty}专家，完成任务：{task}"
        )
```

**2. 辩论结构实现：**
```python
class DebateSystem:
    def __init__(self, agents, judge):
        self.agents = agents
        self.judge = judge

    def debate(self, topic, max_rounds=3):
        history = []

        for round in range(max_rounds):
            for agent in self.agents:
                # 生成论点
                argument = agent.argue(topic, history)
                history.append({
                    "agent": agent.name,
                    "argument": argument
                })

        # 裁判判定
        conclusion = self.judge.decide(topic, history)
        return conclusion
```

### Q19: 常见的Multi-Agent框架有哪些？

**答案：**

| 框架 | 特点 | 适用场景 |
|------|------|---------|
| AutoGPT | 自主任务执行 | 通用任务自动化 |
| MetaGPT | 软件开发团队模拟 | 代码生成 |
| CrewAI | 角色扮演协作 | 团队协作任务 |
| LangGraph | 图结构工作流 | 复杂流程编排 |
| AutoGen | 对话式协作 | 研究实验 |

**CrewAI示例：**
```python
from crewai import Agent, Task, Crew

# 定义Agent
researcher = Agent(
    role="研究员",
    goal="收集全面准确的信息",
    backstory="你是一位资深研究员...",
    tools=[SearchTool(), WebBrowser()]
)

writer = Agent(
    role="作家",
    goal="撰写高质量的内容",
    backstory="你是一位专业作家..."
)

editor = Agent(
    role="编辑",
    goal="确保内容质量",
    backstory="你是一位严格的编辑..."
)

# 定义任务
research_task = Task(
    description="研究AI发展趋势",
    agent=researcher
)

writing_task = Task(
    description="撰写研究报告",
    agent=writer,
    context=[research_task]
)

editing_task = Task(
    description="编辑和完善报告",
    agent=editor,
    context=[writing_task]
)

# 创建团队并执行
crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task]
)
result = crew.kickoff()
```

---

## 7. Agent框架

### Q20: LangChain Agent如何使用？

**答案：**

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain import hub

# 定义工具
def search(query: str) -> str:
    """搜索互联网"""
    return search_api.search(query)

def calculator(expression: str) -> str:
    """计算数学表达式"""
    return str(eval(expression))

tools = [
    Tool(name="Search", func=search, description="搜索互联网获取信息"),
    Tool(name="Calculator", func=calculator, description="计算数学表达式"),
]

# 创建Agent
llm = ChatOpenAI(model="gpt-4")
prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt)

# 创建执行器
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10
)

# 执行
result = agent_executor.invoke({"input": "北京今天的天气温度是多少华氏度？"})
```

### Q21: LangGraph如何构建复杂Agent？

**答案：**

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

# 定义状态
class AgentState(TypedDict):
    messages: List[str]
    next_action: str
    result: str

# 定义节点函数
def analyze(state: AgentState):
    """分析任务"""
    analysis = llm.analyze(state["messages"][-1])
    return {"next_action": analysis["action"]}

def search(state: AgentState):
    """搜索信息"""
    result = search_tool.search(state["messages"][-1])
    return {"messages": state["messages"] + [result]}

def generate(state: AgentState):
    """生成回答"""
    answer = llm.generate(state["messages"])
    return {"result": answer}

def decide_next(state: AgentState):
    """决定下一步"""
    if state["next_action"] == "search":
        return "search"
    elif state["next_action"] == "generate":
        return "generate"
    else:
        return END

# 构建图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("analyze", analyze)
workflow.add_node("search", search)
workflow.add_node("generate", generate)

# 添加边
workflow.set_entry_point("analyze")
workflow.add_conditional_edges("analyze", decide_next)
workflow.add_edge("search", "analyze")
workflow.add_edge("generate", END)

# 编译并运行
app = workflow.compile()
result = app.invoke({"messages": ["今天北京天气怎么样？"], "next_action": "", "result": ""})
```

---

## 8. 实战案例

### Q22: 实现一个简单的ReAct Agent

**答案：**

```python
import re
import json

class SimpleReActAgent:
    def __init__(self, llm, tools):
        self.llm = llm
        self.tools = {t.name: t for t in tools}

    def run(self, question, max_steps=10):
        prompt = self._build_prompt(question)
        steps = []

        for _ in range(max_steps):
            # 获取LLM输出
            response = self.llm.generate(prompt)
            steps.append(response)

            # 检查是否完成
            if "Final Answer:" in response:
                return self._extract_answer(response)

            # 解析并执行Action
            action_match = re.search(r"Action: (\w+)\nAction Input: (.+)", response)
            if action_match:
                action_name = action_match.group(1)
                action_input = action_match.group(2).strip()

                # 执行工具
                if action_name in self.tools:
                    observation = self.tools[action_name].run(action_input)
                else:
                    observation = f"Error: Tool {action_name} not found"

                # 更新prompt
                prompt += f"{response}\nObservation: {observation}\nThought:"
            else:
                prompt += f"{response}\nThought:"

        return "达到最大步数限制"

    def _build_prompt(self, question):
        tool_desc = "\n".join([f"- {t.name}: {t.description}" for t in self.tools.values()])
        return f"""Answer the following question using the available tools.

Available tools:
{tool_desc}

Use the format:
Thought: your reasoning
Action: tool name
Action Input: input to the tool
Observation: tool output
... (repeat as needed)
Thought: I now know the final answer
Final Answer: your answer

Question: {question}
Thought:"""

    def _extract_answer(self, response):
        match = re.search(r"Final Answer: (.+)", response, re.DOTALL)
        return match.group(1).strip() if match else response

# 使用示例
from langchain.tools import DuckDuckGoSearchRun, PythonREPLTool

tools = [
    DuckDuckGoSearchRun(),
    PythonREPLTool()
]

agent = SimpleReActAgent(llm, tools)
result = agent.run("2024年诺贝尔物理学奖得主是谁？他们的主要贡献是什么？")
print(result)
```

### Q23: 实现一个带记忆的对话Agent

**答案：**

```python
class ConversationalAgent:
    def __init__(self, llm, tools, memory_size=10):
        self.llm = llm
        self.tools = tools
        self.conversation_history = []
        self.memory_size = memory_size
        self.entity_memory = {}

    def chat(self, user_input):
        # 1. 更新对话历史
        self.conversation_history.append({"role": "user", "content": user_input})

        # 2. 提取实体
        entities = self._extract_entities(user_input)
        self._update_entity_memory(entities)

        # 3. 构建上下文
        context = self._build_context()

        # 4. 决定是否需要使用工具
        needs_tool, tool_call = self._decide_tool_use(user_input, context)

        if needs_tool:
            # 执行工具
            tool_result = self._execute_tool(tool_call)
            context += f"\n\n工具调用结果：{tool_result}"

        # 5. 生成回复
        response = self._generate_response(user_input, context)

        # 6. 更新历史
        self.conversation_history.append({"role": "assistant", "content": response})

        # 7. 维护历史长度
        if len(self.conversation_history) > self.memory_size * 2:
            self._compress_history()

        return response

    def _build_context(self):
        # 构建对话上下文
        history_text = "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.conversation_history[-self.memory_size:]
        ])

        # 添加实体记忆
        entity_text = "\n".join([
            f"- {entity}: {info}"
            for entity, info in self.entity_memory.items()
        ])

        return f"对话历史：\n{history_text}\n\n已知信息：\n{entity_text}"

    def _extract_entities(self, text):
        """使用LLM提取实体"""
        prompt = f"从以下文本中提取关键实体和信息：\n{text}\n\n格式：实体名: 信息"
        return self.llm.generate(prompt)

    def _compress_history(self):
        """压缩旧对话"""
        old_history = self.conversation_history[:-self.memory_size]
        summary = self.llm.summarize(old_history)
        self.conversation_history = [
            {"role": "system", "content": f"之前的对话摘要：{summary}"}
        ] + self.conversation_history[-self.memory_size:]
```

---

## 面试常见问题汇总

### 基础概念
1. Agent和普通LLM的区别？
2. Agent的核心组件有哪些？
3. 什么是ReAct框架？

### 规划与推理
4. CoT和ToT的区别？
5. 如何处理多步复杂任务？
6. 什么是任务分解？

### 工具调用
7. Function Calling如何实现？
8. 如何设计好的工具Schema？
9. 工具调用失败如何处理？

### 记忆系统
10. Agent记忆有哪些类型？
11. 如何管理上下文窗口？
12. 什么是Reflection机制？

### MCP协议
13. MCP是什么？
14. MCP与Function Calling的区别？
15. 如何实现MCP Server？

### Multi-Agent
16. Multi-Agent有哪些协作模式？
17. 如何实现Agent间通信？
18. 常见Multi-Agent框架？

---

## 总结

Agent是LLM应用的重要方向：

1. **核心能力**：规划、记忆、工具使用、反思
2. **关键框架**：ReAct、CoT、ToT
3. **工具调用**：Function Calling、MCP
4. **记忆管理**：短期/长期记忆、上下文压缩
5. **Multi-Agent**：协作模式、通信机制
6. **实践框架**：LangChain、LangGraph、CrewAI

掌握这些内容，Agent相关的面试问题就能游刃有余！
