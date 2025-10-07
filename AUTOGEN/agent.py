import os
from typing import Optional

from autogen import AssistantAgent


class FinancialReportAgent:
    def __init__(self, model: str):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        api_key = os.getenv("OLLAMA_API_KEY", "ollama")
        self.assistant = AssistantAgent(
            name="llama_financial_analyst",
            llm_config={
                "config_list": [
                    {
                        "model": model,
                        "api_key": api_key,
                        "base_url": base_url,
                    }
                ]
            },
        )

    def generate_report(self, system_directives: str, user_content: str) -> str:
        messages = [
            {"role": "system", "content": system_directives},
            {"role": "user", "content": user_content},
        ]
        reply = self.assistant.generate_reply(messages=messages)
        return reply if isinstance(reply, str) else str(reply)


def build_financial_agent(model: str) -> FinancialReportAgent:
    return FinancialReportAgent(model=model)


