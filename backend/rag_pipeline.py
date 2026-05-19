from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


load_dotenv()

def load_and_split_pdf(pdf_path):

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    chunks = splitter.split_documents(documents)

    return chunks



def create_vectorstore(chunks):
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    pc.Index("rag-docs").delete(delete_all=True)
    vectorstore = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name="rag-docs"
    )   
    return vectorstore

def get_qa_chain(vectorstore):
    llm  = ChatGroq(
        api_key = os.environ.get("GROQ_API_KEY"),
        model = "llama-3.1-8b-instant")
    
    retriever = vectorstore.as_retriever()

    prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the question based only on the following context:\n{context}"),
    ("placeholder", "{chat_history}"),
    ("human", "{question}"),
    ])  

    chain = (
        {
        "context": RunnableLambda(lambda x: x["question"]) | retriever,
        "question": RunnableLambda(lambda x: x["question"]),
        "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        }
        | prompt| llm
        | StrOutputParser()
    )
    return chain

def answer_question(chain, question, chat_history):
    response = chain.invoke({"question": question, "chat_history": chat_history})
    return response

if __name__ == "__main__":
    
    chunks = load_and_split_pdf("backend/tiaportal.pdf")
    vectorstore = create_vectorstore(chunks)
    chain = get_qa_chain(vectorstore)
    
    chat_history = []
    
    while True:
        user_input = input("\nAsk a question (or 'quit' to exit): ")
        if user_input.lower() == "quit":
            break
        
        response = answer_question(chain, user_input, chat_history)
        print(f"\nAnswer: {response}")
        
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response))