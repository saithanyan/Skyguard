"""Public facade for the SKYGUARD Drone Security Analyst Agent."""

from __future__ import annotations

from typing import Any, Callable

from agents.conversation_memory import ConversationMemory
from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from database.db import SkyguardDatabase
from engine.agent_workflow import AgentWorkflow


class SecurityAnalystAgent:
    """Answers natural-language security questions grounded in SQLite evidence."""

    def __init__(
        self,
        db: SkyguardDatabase | None = None,
        llm_synthesizer: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self.db = db or SkyguardDatabase()
        self.memory = ConversationMemory()
        self.retrieval_agent = RetrievalAgent(self.db)
        self.reasoning_agent = ReasoningAgent(llm_synthesizer=llm_synthesizer)
        self.workflow = AgentWorkflow(
            retrieval_agent=self.retrieval_agent,
            reasoning_agent=self.reasoning_agent,
            memory=self.memory,
        )

    def ask(self, question: str) -> dict[str, Any]:
        """Process a natural-language question and return a grounded structured response."""
        return self.workflow.run(question)

    def reset_memory(self) -> None:
        """Clear session conversation history and follow-up context."""
        self.memory.clear()
