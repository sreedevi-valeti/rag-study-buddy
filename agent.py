"""Week 3 — Your first agent.

Upgrades the RAG chatbot into an agent by adding:
  1. A tool (get_order_status) that looks up order data
  2. An agent loop — Gemini decides which tool to call, we run it, feed result back

Run it with:  python agent.py
"""
import json
import sys

import numpy as np
from google.genai import types

import config
from ask import load_index
from rag import get_client, embed_texts


# ---------------------------------------------------------------------------
# PART 1 — The tools (plain Python functions)
# ---------------------------------------------------------------------------

# Mock order database — in a real system this would query a real database
ORDERS = {
    "ORD-001": "Shipped — arriving tomorrow by 6pm",
    "ORD-002": "Processing — expected to ship in 3-5 business days",
    "ORD-003": "Delivered — delivered on June 20th at 2:34pm",
    "ORD-004": "Cancelled — refund issued on June 18th",
}

def get_order_status(order_id: str) -> str:
    """Look up the current status of a customer order.

    Args:
        order_id: The order ID to look up, e.g. ORD-001

    Returns:
        A string describing the current order status.
    """
    status = ORDERS.get(order_id.upper())
    if status:
        return f"Order {order_id}: {status}"
    return f"Order {order_id} not found. Please check the order ID and try again."


def search_papers(question: str) -> str:
    """Search the AI Agents course papers for information relevant to the question.

    Args:
        question: The question to search for in the course papers.

    Returns:
        Relevant excerpts from the papers with source citations.
    """
    # Reuse the exact same RAG retrieval logic from ask.py
    client = get_client()
    embeddings, chunks = load_index()

    q_vec = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
    scores = embeddings @ q_vec
    top_idx = np.argsort(scores)[::-1][:config.TOP_K]
    top = [chunks[i] for i in top_idx]

    return "\n\n".join(
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}"
        for c in top
    )


# ---------------------------------------------------------------------------
# PART 2 — Tell Gemini what tools exist (the descriptions it reads)
# ---------------------------------------------------------------------------

# The google-genai SDK can read Python type hints + docstrings to build this
# automatically. We pass the functions directly as tools.
TOOLS = [get_order_status, search_papers]


# ---------------------------------------------------------------------------
# PART 3 — The agent system prompt (the harness instructions)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful support agent for an AI course platform.

You have two tools:
- get_order_status: use this when someone asks about an order, shipping, or delivery
- search_papers:    use this when someone asks about AI agents, the course content,
                    or anything from the learning materials

Always use a tool to find information — do not guess.
When answering from search_papers, cite the source and page number.
If you cannot help with something, say so clearly."""


# ---------------------------------------------------------------------------
# PART 4 — The agent loop (the new part — this is what makes it an agent)
# ---------------------------------------------------------------------------

# Maps tool name (string from Gemini) → actual Python function to call
TOOL_MAP = {
    "get_order_status": get_order_status,
    "search_papers": search_papers,
}

def run_agent(question: str):
    client = get_client()

    # The conversation history — starts with the user's question
    # As the loop runs, tool calls and results are added here
    messages = [
        types.Content(role="user", parts=[types.Part(text=question)])
    ]

    print(f"\nQuestion: {question}")
    print("-" * 50)

    # THE AGENT LOOP — keeps going until Gemini gives a final text answer
    for step in range(10):  # max 10 steps to prevent infinite loops
        response = client.models.generate_content(
            model=config.GEN_MODEL,
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=TOOLS,
            ),
        )

        part = response.candidates[0].content.parts[0]

        # ── Did Gemini decide to call a tool? ──────────────────────────────
        if part.function_call:
            tool_name = part.function_call.name
            tool_args = dict(part.function_call.args)

            print(f"  [step {step+1}] Gemini calls tool: {tool_name}({tool_args})")

            # WE run the tool (Gemini never runs code directly)
            tool_fn = TOOL_MAP[tool_name]
            result = tool_fn(**tool_args)

            print(f"  [step {step+1}] Tool returned: {result[:80]}...")

            # Add Gemini's tool-call request + our tool result to the conversation
            # so Gemini can read the result in the next loop iteration
            messages.append(response.candidates[0].content)  # Gemini's request
            messages.append(types.Content(                    # our result
                role="user",
                parts=[types.Part(
                    function_response=types.FunctionResponse(
                        name=tool_name,
                        response={"result": result},
                    )
                )]
            ))

        # ── Gemini gave a final text answer — we're done ───────────────────
        else:
            print(f"\nAnswer:\n{part.text.strip()}")
            print(f"\n[Used {step+1} step(s)]")
            return

    print("Agent reached max steps without a final answer.")


def main():
    print("Agent ready — ask about the course OR about an order (e.g. 'What is ORD-001?')")
    print("Press Ctrl+C to quit.\n")

    # Demo questions if run without arguments
    if len(sys.argv) > 1:
        run_agent(" ".join(sys.argv[1:]))
        return

    while True:
        try:
            q = input("Question: ").strip()
            if q:
                run_agent(q)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break


if __name__ == "__main__":
    main()
