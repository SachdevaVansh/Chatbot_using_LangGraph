from langgraph.graph import StateGraph, START, END 
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages 
from dotenv import load_dotenv
from euriai.langchain import EuriaiChatModel
import sqlite3
import os 

load_dotenv()
api_key=os.getenv("EURI_API_KEY")

llm=EuriaiChatModel(api_key=api_key,model="llama-4-scout-17b-16e-instruct")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages=state['messages']
    response=llm.invoke(messages)

    return {"messages":[response]}

#Creating a database using sqlite3
conn=sqlite3.connect(database="chatbot.db",check_same_thread=False)

##Checkpointer 
checkpointer= SqliteSaver(conn=conn)

graph=StateGraph(ChatState)

graph.add_node("chat_node",chat_node)

graph.add_edge(START, "chat_node")

graph.add_edge("chat_node", END)

chatbot=graph.compile(checkpointer=checkpointer)

## Extracting the number of threads to be passed to the frontend ... because vahan par humhe st.session_state mei datbase load krna pdega
def retrieve_all_threads():
    all_threads=set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)   
