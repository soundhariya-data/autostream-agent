# agent.py
# LangGraph-based conversational agent for AutoStream.
# State machine with 4 nodes: classify_intent, greet, rag_answer, lead_capture

import os
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import operator

from rag_engine import RAGEngine
from tools import mock_lead_capture
from dotenv import load_dotenv
load_dotenv()   # Reads .env file and sets environment variables


# ── 1. STATE DEFINITION ──────────────────────────────────────────────────────
# This TypedDict defines everything the agent remembers across turns.
# LangGraph passes this state object between every node.

class AgentState(TypedDict):
    messages: Annotated[List, operator.add]   # Full conversation history
    intent: str                                # Current classified intent
    lead_name: str                             # Collected from user
    lead_email: str                            # Collected from user
    lead_platform: str                         # Collected from user
    lead_captured: bool                        # True once tool has fired
    waiting_for: str                           # Which field we're currently asking for


# ── 2. INITIALIZE LLM AND RAG ────────────────────────────────────────────────

def get_llm():
    """Return Gemini 2.5 Flash via LangChain."""
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        temperature=0.3,   # Low = factual and consistent
    )

rag = RAGEngine()   # Load knowledge base once at startup
llm = get_llm()


# ── 3. NODE: classify_intent ─────────────────────────────────────────────────

def classify_intent(state: AgentState) -> AgentState:
    """
    First node — reads the latest user message and classifies intent into:
    - 'greeting'     : casual hello, how are you, etc.
    - 'product_query': questions about pricing, features, policies
    - 'high_intent'  : user wants to sign up, try, or buy
    
    Uses the LLM with a strict classification prompt.
    Returns updated state with 'intent' field set.
    """
    # If we're mid-lead-collection, keep that flow going
    if state.get("waiting_for") and not state.get("lead_captured"):
        return {**state, "intent": "high_intent"}
    
    last_message = state["messages"][-1].content
    
    classification_prompt = f"""You are an intent classifier for AutoStream, a video editing SaaS.

Classify this user message into EXACTLY ONE of these three categories:
1. greeting       - casual greetings, small talk, "hi", "hello", "how are you"
2. product_query  - questions about pricing, features, plans, policies, refunds, support
3. high_intent    - user wants to sign up, try the product, buy a plan, or says something like "I want to use this", "sounds good I'll sign up", "I'm interested in the Pro plan"

User message: "{last_message}"

Respond with ONLY the category name, nothing else. No punctuation, no explanation."""

    response = llm.invoke([HumanMessage(content=classification_prompt)])
    intent = response.content.strip().lower()
    
    # Normalize — if LLM returns anything unexpected, default to product_query
    if intent not in ["greeting", "product_query", "high_intent"]:
        intent = "product_query"
    
    print(f"[Agent] Intent classified: {intent}")
    return {**state, "intent": intent}


# ── 4. NODE: greet ────────────────────────────────────────────────────────────

def greet_node(state: AgentState) -> AgentState:
    """
    Handles casual greetings. Responds warmly and steers toward the product.
    """
    last_message = state["messages"][-1].content
    
    prompt = f"""You are a friendly sales assistant for AutoStream, an AI-powered video editing SaaS for content creators.

The user just said: "{last_message}"

Respond warmly, introduce AutoStream briefly in 1-2 sentences, and invite them to ask about pricing or features.
Keep your response under 3 sentences."""

    response = llm.invoke([HumanMessage(content=prompt)])
    ai_message = AIMessage(content=response.content)
    
    return {**state, "messages": [ai_message]}


# ── 5. NODE: rag_answer ───────────────────────────────────────────────────────

def rag_node(state: AgentState) -> AgentState:
    """
    Handles product/pricing questions using RAG.
    
    Steps:
    1. Take the user's question
    2. Retrieve relevant chunks from the knowledge base
    3. Build a context-augmented prompt
    4. Let Gemini generate a grounded answer
    """
    last_message = state["messages"][-1].content
    
    # Step 1: Retrieve relevant context
    context = rag.retrieve(last_message, top_k=3)
    print(f"[RAG] Retrieved context:\n{context}\n")
    
    # Step 2: Build prompt with context
    system_prompt = """You are a helpful sales assistant for AutoStream, an AI-powered video editing platform.
    
Answer the user's question using ONLY the information provided in the context below.
If the answer is not in the context, say "I don't have that specific information, but I'd be happy to connect you with our team."
Do not make up pricing, features, or policies.
At the end of your response, gently ask if they'd like to sign up or learn more."""

    user_prompt = f"""Context from AutoStream knowledge base:
{context}

User question: {last_message}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])
    
    ai_message = AIMessage(content=response.content)
    return {**state, "messages": [ai_message]}


# ── 6. NODE: lead_capture ─────────────────────────────────────────────────────

def lead_capture_node(state: AgentState) -> AgentState:
    """
    Handles high-intent users. Collects name, email, platform one at a time.
    Only calls mock_lead_capture() when ALL THREE are collected.
    
    State machine within the node:
    - waiting_for == '' or None  → start collection, ask for name
    - waiting_for == 'name'      → save name, ask for email
    - waiting_for == 'email'     → save email, ask for platform
    - waiting_for == 'platform'  → save platform, fire the tool
    """
    last_message = state["messages"][-1].content.strip()
    waiting_for  = state.get("waiting_for", "")
    lead_name    = state.get("lead_name", "")
    lead_email   = state.get("lead_email", "")
    lead_platform= state.get("lead_platform", "")

    # ── Case 1: Just entered high_intent, start collecting ──
    if not waiting_for:
        ai_msg = AIMessage(content=(
            "That's wonderful! I'd love to get you set up with AutoStream. "
            "To get started, could I get your full name?"
        ))
        return {**state, "messages": [ai_msg], "waiting_for": "name"}

    # ── Case 2: We asked for name, now save it and ask for email ──
    if waiting_for == "name":
        lead_name = last_message
        ai_msg = AIMessage(content=(
            f"Great, {lead_name}! And what's the best email address to reach you at?"
        ))
        return {**state,
                "messages": [ai_msg],
                "lead_name": lead_name,
                "waiting_for": "email"}

    # ── Case 3: We asked for email, save it and ask for platform ──
    if waiting_for == "email":
        lead_email = last_message
        ai_msg = AIMessage(content=(
            "Perfect! Last question — which platform do you primarily create content for? "
            "(e.g. YouTube, Instagram, TikTok, LinkedIn)"
        ))
        return {**state,
                "messages": [ai_msg],
                "lead_email": lead_email,
                "waiting_for": "platform"}

    # ── Case 4: We have all three — fire the tool ──
    if waiting_for == "platform":
        lead_platform = last_message
        
        # Call the mock lead capture tool
        result = mock_lead_capture(lead_name, lead_email, lead_platform)
        
        ai_msg = AIMessage(content=result)
        return {**state,
                "messages": [ai_msg],
                "lead_platform": lead_platform,
                "waiting_for": "",
                "lead_captured": True}

    # Fallback — shouldn't reach here
    ai_msg = AIMessage(content="I'm sorry, something went wrong. Let's start over — what's your name?")
    return {**state, "messages": [ai_msg], "waiting_for": "name"}


# ── 7. ROUTING FUNCTION ───────────────────────────────────────────────────────

def route_intent(state: AgentState) -> str:
    """
    After classify_intent runs, this function tells LangGraph
    which node to go to next based on the intent.
    
    Returns the name of the next node as a string.
    """
    intent = state.get("intent", "product_query")
    
    if intent == "greeting":
        return "greet"
    elif intent == "high_intent":
        return "lead_capture"
    else:
        return "rag_answer"


# ── 8. BUILD THE GRAPH ────────────────────────────────────────────────────────

def build_agent():
    """
    Assemble all nodes into a LangGraph StateGraph.
    
    Graph structure:
    START → classify_intent → [greet | rag_answer | lead_capture] → END
    """
    graph = StateGraph(AgentState)
    
    # Register nodes
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("greet",           greet_node)
    graph.add_node("rag_answer",      rag_node)
    graph.add_node("lead_capture",    lead_capture_node)
    
    # Entry point
    graph.set_entry_point("classify_intent")
    
    # Conditional routing after intent classification
    graph.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "greet":        "greet",
            "rag_answer":   "rag_answer",
            "lead_capture": "lead_capture",
        }
    )
    
    # All nodes lead to END (agent returns response, waits for next user input)
    graph.add_edge("greet",        END)
    graph.add_edge("rag_answer",   END)
    graph.add_edge("lead_capture", END)
    
    return graph.compile()


# Create the compiled agent (imported by main.py)
agent = build_agent()
print("[Agent] LangGraph agent compiled successfully.")