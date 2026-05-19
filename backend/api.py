from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from rag_pipeline import load_and_split_pdf, create_vectorstore, get_qa_chain, answer_question
import os
import shutil
from langchain_core.messages import HumanMessage, AIMessage


vectorstore = None
chain = None
chat_history = []


app = FastAPI()

class QuestionRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    with open("temp.pdf", "wb") as f:
        shutil.copyfileobj(file.file,f)
    
    chunks = load_and_split_pdf("temp.pdf")

    global vectorstore, chain, chat_history
    chat_history = []
    vectorstore = create_vectorstore(chunks)
    chain = get_qa_chain(vectorstore)

    return {"status": "Success!"}

@app.post("/ask")
def ask_question(request: QuestionRequest):
    if chain is None:
        raise HTTPException(status_code=400, detail ="No file uploaded yet")
    response = answer_question(chain, request.question, chat_history)
    chat_history.append(HumanMessage(content=request.question))
    chat_history.append(AIMessage(content=response))

    return {"answer": response}
