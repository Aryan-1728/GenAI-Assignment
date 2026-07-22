"""Document-driven multi-agent QA workflow using Groq and LangGraph."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph


ROOT = Path(__file__).resolve().parent
DEFAULT_REQUIREMENTS = ROOT / "requirements.md"


class QAAgentState(TypedDict):
    requirement: str
    analysis: str
    test_cases: str
    security_review: str
    review: str


def read_requirements(path: Path) -> str:
    """Read and validate the document passed to the workflow."""
    if not path.is_file():
        raise FileNotFoundError(f"Requirements document not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Requirements document is empty: {path}")
    return text


def build_workflow() -> object:
    """Build the four-agent sequential workflow."""
    load_dotenv(ROOT / ".env")

    def clip(text: str, limit: int = 1200) -> str:
        """Keep chained prompts below Groq's free-tier token-per-minute limit."""
        return text if len(text) <= limit else text[:limit] + "\n[output clipped]"

    model = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        temperature=0.2,
        max_tokens=350,
        max_retries=1,
    )

    def call_specialist(system_prompt: str, task: str) -> str:
        response = model.invoke([("system", system_prompt), ("human", task)])
        content = response.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                block.get("text", str(block)) if isinstance(block, dict) else str(block)
                for block in content
            )
        return str(content)

    def requirements_analyst(state: QAAgentState):
        return {
            "analysis": call_specialist(
                """You are a senior QA requirements analyst. Analyze only the supplied document.
Identify actors, business rules, acceptance criteria, dependencies, risks, missing details,
and contradictions. Clearly label assumptions and never invent requirements.""",
                f"Requirements document:\n\n{state['requirement']}",
            )
        }

    def test_designer(state: QAAgentState):
        return {
            "test_cases": call_specialist(
                """You are a senior test designer. Create a compact Markdown table with columns:
ID, scenario, preconditions, steps, expected result, test type, and priority. Cover positive,
negative, boundary, security, and failure paths. For vague or missing requirements, create
clarification tests and mark the uncertainty rather than guessing.""",
                f"Requirements:\n{clip(state['requirement'])}\n\nAnalysis:\n{clip(state['analysis'])}",
            )
        }

    def security_reviewer(state: QAAgentState):
        return {
            "security_review": call_specialist(
                """You are a security reviewer. Review the requirement and proposed tests for
authentication, authorization, secrets, privacy, abuse prevention, enumeration, replay,
input validation, and auditability. Identify concrete security tests and unresolved risks.
Do not claim a control exists unless the document states it.""",
                f"Requirements:\n{clip(state['requirement'])}\n\nAnalysis:\n{clip(state['analysis'])}\n\nProposed tests:\n{clip(state['test_cases'])}",
            )
        }

    def qa_reviewer(state: QAAgentState):
        return {
            "review": call_specialist(
                """You are a critical QA lead. Review all artifacts for coverage, correctness,
duplication, testability, unresolved ambiguity, conflicting requirements, and business risk.
Finish with exactly one of APPROVE or REVISE followed by a short reason. Missing information
must be reported as a release risk, not filled in by assumption.""",
                f"Requirements:\n{clip(state['requirement'], 700)}\n\nAnalysis:\n{clip(state['analysis'], 700)}\n\nTest cases:\n{clip(state['test_cases'], 700)}\n\nSecurity review:\n{clip(state['security_review'], 700)}",
            )
        }

    builder = StateGraph(QAAgentState)
    builder.add_node("requirements_analyst", requirements_analyst)
    builder.add_node("test_designer", test_designer)
    builder.add_node("security_reviewer", security_reviewer)
    builder.add_node("qa_reviewer", qa_reviewer)
    builder.add_edge(START, "requirements_analyst")
    builder.add_edge("requirements_analyst", "test_designer")
    builder.add_edge("test_designer", "security_reviewer")
    builder.add_edge("security_reviewer", "qa_reviewer")
    builder.add_edge("qa_reviewer", END)
    return builder.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Groq multi-agent QA workflow.")
    parser.add_argument("document", nargs="?", type=Path, default=DEFAULT_REQUIREMENTS)
    args = parser.parse_args()

    document = args.document if args.document.is_absolute() else ROOT / args.document
    requirement = read_requirements(document)
    workflow = build_workflow()
    result = workflow.invoke(
        {"requirement": requirement, "analysis": "", "test_cases": "", "security_review": "", "review": ""}
    )

    sections = [
        ("REQUIREMENTS DOCUMENT", result["requirement"]),
        ("REQUIREMENTS ANALYST", result["analysis"]),
        ("TEST DESIGNER", result["test_cases"]),
        ("SECURITY REVIEWER", result["security_review"]),
        ("QA REVIEWER", result["review"]),
    ]
    for heading, content in sections:
        print(f"\n{'=' * 18} {heading} {'=' * 18}\n{content}")


if __name__ == "__main__":
    main()
