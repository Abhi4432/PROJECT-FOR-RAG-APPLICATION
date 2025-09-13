import streamlit as st
from langchain.chains import create_history_aware_retriever , create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
import os
from dotenv import load_dotenv
load_dotenv()

## Langsmith tracking

os.environ['LANGCHAIN_API_KEY'] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Q&A CHatbot"
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system" , "You are a helpful assistant. Please respond to the user queries"),
        ("user" , "Question:{question}")
    ]
)

def generate_response(question , api_key , model , temperature, max_tokens):
    llm = ChatGroq(model=model , groq_api_key = api_key , temperature=temperature ,max_tokens=max_tokens)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({'question':question})
    return answer


st.title("Conversational chatbot with GROQ")
st.write("Upload PDF's and chat with their content")

api_key = st.sidebar.text_input("Enter your groq api key", type="password")

if api_key:
    llm = ChatGroq( "llama-3.1-8b-instant", groq_api_key = api_key)

    session_id = st.text_input("Session ID" , value = "default_session")
    


temperature = st.sidebar.slider("temperature" , min_value=0.0 , max_value=1.0 , value = 0.7)
max_tokens = st.sidebar.slider("Max tokens" , min_value=50, max_value=300 , value = 150)


st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input , api_key, llm, temperature , max_tokens)
    st.write(response)
else:
    st.write("Please provide the query")






