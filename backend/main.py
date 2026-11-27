from langchain_core.messages import AIMessage, HumanMessage
from graph import build_graph

WELCOME = "Hello! I'm your AI assistant. How can I help you today?"
EXIT_WORDS = {"quit", "exit", "bye"}

def run_chat():
    app = build_graph()
    state = {"messages": [AIMessage(content=WELCOME)]}
    print(f"ai: {WELCOME}")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in EXIT_WORDS:
            break
        if not user_input:
            continue
        state = app.invoke({"messages": state["messages"] + [HumanMessage(content=user_input)]})
        print(f"ai: {state['messages'][-1].content}")

if __name__ == "__main__":
    run_chat()
