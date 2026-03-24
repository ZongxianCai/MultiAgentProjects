"""
使用 CrewAI 的 LLM 类配置大模型接口，以 OpenAI 兼容的 API 接口为例
"""
from crewai import LLM, Agent, Task
import os


llm = LLM(
    model="qwen3.5-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv("DASHSCOPE_BASE_URL")
)

# 不通过 Agent，LLM 直接调用
prompt = "What is the capital of China？"
response = llm.call([{"role": "user", "content": prompt}])
print(response)

# 将配置好的 LLM 传递给 Agent
agent = Agent(
    role="Assistant",
    goal="Answer the question",
    backstory="You are a helpful assistant that can answer questions.",
    llm=llm,
    verbose=True
)

task = Task(
    description="Answer the question",
    expected_output="The capital of China is Beijing.",
    agent=agent
)

result = agent.execute_task(task)
print(result)
