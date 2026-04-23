# main.py
# Entry point — runs the conversational chat loop.

from langchain_core.messages import HumanMessage
from agent import agent, AgentState

def run_chat():
    """
    Main conversation loop.
    Maintains state across all turns using the AgentState TypedDict.
    """
    print("\n" + "="*55)
    print("  AutoStream AI Agent — Powered by Gemini 2.5 Flash")
    print("  Type 'quit' or 'exit' to end the session.")
    print("="*55 + "\n")
    
    # Initialize state — this persists across ALL conversation turns
    state: AgentState = {
        "messages":      [],
        "intent":        "",
        "lead_name":     "",
        "lead_email":    "",
        "lead_platform": "",
        "lead_captured": False,
        "waiting_for":   "",
    }

    while True:
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Agent: Thanks for chatting! Have a great day.")
            break
        
        # Add user message to state
        state["messages"].append(HumanMessage(content=user_input))
        
        # Run the LangGraph agent — it processes the full state and returns updated state
        state = agent.invoke(state)
        
        # Print the latest AI response (last message in the list)
        ai_response = state["messages"][-1].content
        print(f"\nAgent: {ai_response}\n")
        
        # If lead is captured, we can keep chatting or exit
        if state.get("lead_captured"):
            print("[System] Lead successfully captured. Agent continues in support mode.\n")


if __name__ == "__main__":
    run_chat()