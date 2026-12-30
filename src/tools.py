# src/tools.py
"""
Custom LangChain tools available to the Agentic RAG agent.

Tools:
- RAGRetrievalTool  : Retrieves context from the vector / hybrid store.
- WebSearchTool     : DuckDuckGo-based fallback web search.
- WikipediaTool     : Wikipedia lookup for factual questions.
- CalculatorTool    : Arithmetic evaluator that never calls eval().
"""

import ast
import logging
import math
import operator
from typing import Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field

from src.retriever import retrieve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input Schemas (Pydantic)
# ---------------------------------------------------------------------------

class QueryInput(BaseModel):
    """Input schema for query-based tools."""
    query: str = Field(..., description="The search or question query.")


class ExpressionInput(BaseModel):
    """Input schema for the calculator tool."""
    expression: str = Field(..., description="A safe mathematical expression, e.g. '2 * (3 + 4)'.")


# ---------------------------------------------------------------------------
# RAG Retrieval Tool
# ---------------------------------------------------------------------------

class RAGRetrievalTool(BaseTool):
    """
    Retrieve relevant documents from the local knowledge base.

    Fuses vector and BM25 keyword retrieval, then reranks.
    Falls back gracefully if the vector store is unavailable.
    """

    name: str = "rag_retrieval"
    description: str = (
        "Use this tool to look up relevant information from the internal knowledge base. "
        "Input should be a specific question or search query."
    )
    args_schema: Type[BaseModel] = QueryInput

    def _run(self, query: str) -> str:
        try:
            docs = retrieve(query, top_k=5)
            if not docs:
                return "No relevant documents found in the knowledge base."
            return "\n\n---\n\n".join(docs)
        except Exception as exc:
            logger.error("RAGRetrievalTool error: %s", exc)
            return f"Knowledge base retrieval failed: {exc}"

    async def _arun(self, query: str) -> str:
        return self._run(query)


# ---------------------------------------------------------------------------
# Web Search Tool
# ---------------------------------------------------------------------------

class WebSearchTool(BaseTool):
    """
    Search the web using DuckDuckGo for recent or external information.

    Used as a fallback when the knowledge base has no relevant results.
    """

    name: str = "web_search"
    description: str = (
        "Search the internet using DuckDuckGo for up-to-date information. "
        "Use when the knowledge base doesn't have an answer."
    )
    args_schema: Type[BaseModel] = QueryInput

    def _run(self, query: str) -> str:
        try:
            from langchain_community.tools import DuckDuckGoSearchRun
            search = DuckDuckGoSearchRun()
            result = search.run(query)
            logger.info("Web search completed for query: '%s'", query)
            return result
        except Exception as exc:
            logger.error("WebSearchTool error: %s", exc)
            return f"Web search failed: {exc}"

    async def _arun(self, query: str) -> str:
        return self._run(query)


# ---------------------------------------------------------------------------
# Wikipedia Tool
# ---------------------------------------------------------------------------

class WikipediaTool(BaseTool):
    """
    Look up factual information on Wikipedia.

    Best for biographical, historical, or definitional queries.
    """

    name: str = "wikipedia_search"
    description: str = (
        "Search Wikipedia for factual, biographical, or encyclopedic information. "
        "Useful for historical events, definitions, and well-known entities."
    )
    args_schema: Type[BaseModel] = QueryInput

    def _run(self, query: str) -> str:
        try:
            from langchain_community.tools import WikipediaQueryRun
            from langchain_community.utilities import WikipediaAPIWrapper
            wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
            result = wiki.run(query)
            logger.info("Wikipedia search completed for query: '%s'", query)
            return result
        except Exception as exc:
            logger.error("WikipediaTool error: %s", exc)
            return f"Wikipedia search failed: {exc}"

    async def _arun(self, query: str) -> str:
        return self._run(query)


# ---------------------------------------------------------------------------
# Calculator Tool
# ---------------------------------------------------------------------------

_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "abs": abs, "round": round, "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    """
    Evaluate arithmetic only.

    The expression comes from an LLM that reads web pages and documents, so it is
    untrusted: eval() with an empty builtins dict can still be escaped.
    """
    if len(expression) > 200:
        raise ValueError("expression is too long")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or abs(left) > 1e6):
                raise ValueError("power is too large")
            return _BINARY[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and not node.keywords):
            values = [visit(a) for a in node.args]
            # round(1, -10**7) takes minutes on Python integers.
            if node.func.id == "round" and len(values) > 1 and abs(values[1]) > 100:
                raise ValueError("round precision is too large")
            return _FUNCTIONS[node.func.id](*values)
        raise ValueError("only numbers, + - * / // % ** and basic math functions are allowed")

    return visit(ast.parse(expression.strip(), mode="eval").body)


class CalculatorTool(BaseTool):
    """Evaluate arithmetic expressions without eval()."""

    name: str = "calculator"
    description: str = (
        "Evaluate mathematical expressions. "
        "Input must be a numeric expression like '2 ** 10' or 'sqrt(144)'."
    )
    args_schema: Type[BaseModel] = ExpressionInput

    def _run(self, expression: str) -> str:
        try:
            return str(safe_eval(expression))
        except Exception as exc:
            logger.warning("CalculatorTool failed for '%s': %s", expression, exc)
            return f"Could not evaluate expression: {exc}"

    async def _arun(self, expression: str) -> str:
        return self._run(expression)


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

def get_tools() -> list:
    """
    Return all tools available to the agent.

    Returns:
        A list of instantiated LangChain tool objects.
    """
    return [
        RAGRetrievalTool(),
        WebSearchTool(),
        WikipediaTool(),
        CalculatorTool(),
    ]
