from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv(override=True)

import os
groq_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    temperature=0.5,
    model_name="qwen/qwen3.8-27b",
    groq_api_key=groq_key
)
