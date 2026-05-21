import gradio as gr
import sys
import os
from langchain_core.messages import HumanMessage, AIMessage

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))
from rag_pipeline import load_and_split_pdf, create_vectorstore, get_qa_chain, answer_question

def upload_pdf(file_path, chain_state):
    if file_path == None:
        return None,"No file Uploaded, upload a file to continue"
    
    try:
        chunks = load_and_split_pdf(file_path)
        vectorstore = create_vectorstore(chunks)
        chain = get_qa_chain(vectorstore)
        return chain, "✅ PDF uploaded successfully! You can now ask questions."
    except Exception as e:
        return None, "❌ Upload failed: " + str(e)

def chat(message,history, chain_state):
    langchain_history = []
    
    if chain_state is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "Please upload a PDF first."})
        return history
    for pair in history:
        if pair["role"] == "user":
            langchain_history.append(HumanMessage(content=pair["content"]))
        elif pair["role"] == "assistant":
            langchain_history.append(AIMessage(content=pair["content"]))
    
    try:
        response = answer_question(chain_state, message, langchain_history)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": response})
        return history
        
    except Exception as e:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "❌ Error: " + str(e)})
        return history
    
with gr.Blocks(title="RAG Document Intelligence") as demo:
    gr.Markdown("RAG Document Intelligence")
    chain_state = gr.State(value=None)
    pdf_upload = gr.File(file_types=[".pdf"])
    status = gr.Markdown("Upload a PDF to get started")
    chatbot = gr.Chatbot(value=[])
    message_input = gr.Textbox(placeholder="Ask a question about your PDF...")
    submit_button = gr.Button("Send")
    
    pdf_upload.change(
    fn=upload_pdf,
    inputs=[pdf_upload, chain_state],
    outputs=[chain_state, status]
    )
   
    submit_button.click(
    fn=chat,
    inputs=[message_input, chatbot, chain_state],
    outputs=[chatbot]
    ).then(
    fn=lambda: "",
    outputs=[message_input]
    )

    message_input.submit(
    fn=chat,
    inputs=[message_input, chatbot, chain_state],
    outputs=[chatbot]
    ).then(
    fn=lambda: "",
    outputs=[message_input]
    )


if __name__ == "__main__":
    demo.launch()