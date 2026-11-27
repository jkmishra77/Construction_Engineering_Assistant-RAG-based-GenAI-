from typing_extensions import TypedDict
from typing import Annotated, List
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from backend.llm import llm

class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def chatbot_node(state: ChatState):
    # add_messages appends the reply to the existing history
    return {"messages": [llm.invoke(state["messages"])]}

# One graph run answers one user message; main.py owns the conversation loop
def build_graph():
    graph = StateGraph(ChatState)
    graph.add_node("chatbot_node", chatbot_node)
    graph.add_edge(START, "chatbot_node")
    graph.add_edge("chatbot_node", END)
    return graph.compile()
