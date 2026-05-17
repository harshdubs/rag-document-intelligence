from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from langchain_huggingface import HuggingFaceEmbeddings

def load_and_split_pdf(pdf_path):

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 50)
    chunks = splitter.split_documents(documents)

    return chunks

def create_vectorstore(chunks):
    
    embeddings = HuggingFaceEmbeddings(model_name ="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings,persist_directory = "/app/chroma_db")
    return vectorstore

def get_qa_chain(vectorstore):
    llm  = ChatGroq(
        api_key = os.environ.get("GROQ_API_KEY"),
        model = "llama-3.1-8b-instant")
    
    retriever = vectorstore.as_retriever()

    prompt = ChatPromptTemplate.from_template("""
        Answer the question based only on the following context:
        {context}
        Question: {question}
    """)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt| llm
        | StrOutputParser()
    )
    return chain

def answer_question(chain, question):
    response = chain.invoke(question)
    return response

if __name__ == "__main__":
    
    chunks = load_and_split_pdf("/workspaces/rag-document-intelligence/backend/tiaportal.pdf")
    vectorstore = create_vectorstore(chunks)
    chain = get_qa_chain(vectorstore)
    
    user_input = input("Ask a question: ")
    response = answer_question(chain,user_input)
    print(response)