import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# Import backend modules
from backend.llm import llm
from backend.query import query_vector
from backend.embedding import embeddings

# Load environment variables (useful for local testing)
load_dotenv()

# Set up Streamlit page configuration
st.set_page_config(page_title="GenAI Chat with RAG", layout="wide")
st.title("Engineering Assistant (RAG-enabled GenAI Chatbot)")
st.markdown("""
Welcome, In this present Demo! You can chat with my CV using natural language.  
Try copy-pasting questions like:

1. **Tell me the Professional Summary**  
2. **What are the Projects (Live Demos)?**  
3. **What are the Skills & Expertise in LLMs & Generative AI?**  
4. **What Awards & Certifications has Dr. Mishra received?**
""")

# Session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    # Check if the message is a HumanMessage or AIMessage
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    st.chat_message(role).write(msg.content)

# Input box
user_input = st.chat_input("Ask me anything...")

if user_input:
    # Display the user's actual question in the chat interface
    st.chat_message("user").write(user_input)

    with st.spinner("Searching CV and generating response..."):
        # Step 1: Embed user query
        embedded_vector = embeddings.embed_query(user_input)

        # Step 2: Query Pinecone
        results = query_vector(embedded_vector, top_k=3)
        
        context_chunks = [
            match.metadata["text"]
            for match in results.matches
            if match.metadata and "text" in match.metadata
        ]
        context_text = "\n".join(context_chunks)

        # Step 3: Construct prompts and update state
        # Append ONLY the raw user question to the visible session state
        st.session_state.messages.append(HumanMessage(content=user_input))

        # Construct the hidden prompt with context for the LLM
        hidden_prompt = f"Context: Reply to the question of the user from CV of DR J K Mishra:\n{context_text}\n\nUser: {user_input}"
        
        # Create a temporary message list for the LLM that includes the injected context for this specific turn
        llm_messages = st.session_state.messages[:-1] + [HumanMessage(content=hidden_prompt)]

        # Step 4: Get LLM response
        response = llm.invoke(llm_messages)
        
        # Save the assistant's response to the state
        st.session_state.messages.append(response)
        
    # Write the response to the UI
    st.chat_message("assistant").write(response.content)