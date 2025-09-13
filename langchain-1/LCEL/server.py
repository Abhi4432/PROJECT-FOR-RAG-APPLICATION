from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langserve import add_routes
import os


from dotenv import load_dotenv
load_dotenv()
#os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
#os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
#os.environ["LANGCHAIN_TRACING_V2"] ="true"
#os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")

model = ChatGroq(model = "Gemma2-9b-It" , groq_api_key = os.getenv("GROQ_API_KEY"))

generic_template = "Translate the following into {language}: in 10 words only"

prompt_template = ChatPromptTemplate.from_messages(
    [("system" , generic_template),("user","{text}")]
)

parser = StrOutputParser()

chain = prompt_template|model|parser

app = FastAPI(title = "LangChain Server" , version="1.0" , description="Simple runnable Langchain interface")


add_routes(
    app , chain , path = "/chain"

)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)






