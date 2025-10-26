import os
import streamlit as st
from streamlit_chat import message
from dotenv import load_dotenv         

# Load environment variables from .env file
load_dotenv()

# Force override env variable from .env contents
os.environ['PPLX_API_KEY'] = os.getenv('PPLX_API_KEY') or ''

from langchain_text_splitters import RecursiveCharacterTextSplitter  # split text to chunks
from langchain_community.embeddings import HuggingFaceEmbeddings
             # Converts text to vectors
from langchain_community.vectorstores import FAISS
                            # Stores vectors for fast search to store, embeddings
from langchain.chains import  ConversationalRetrievalChain


          # Connects retriever + LLM for Q&A
from langchain.memory import ConversationBufferMemory                # Remembers chat history

# Import Perplexity chat model (optional)
from langchain_community.chat_models import ChatPerplexity


# Transformers imports for perplexity calculation
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch

def calculate_perplexity(text):
    model_id = "distilgpt2"
    model = GPT2LMHeadModel.from_pretrained(model_id)
    tokenizer = GPT2TokenizerFast.from_pretrained(model_id)
    encodings = tokenizer(text, return_tensors="pt")
    max_length = model.config.n_positions
    stride = 512
    lls = []
    for i in range(0, encodings.input_ids.size(1), stride):
        begin_loc = max(i + stride - max_length, 0)
        end_loc = i + stride
        trg_len = end_loc - i
        input_ids = encodings.input_ids[:, begin_loc:end_loc]
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            log_likelihood = outputs.loss * trg_len
        lls.append(log_likelihood)
    ppl = torch.exp(torch.stack(lls).sum() / end_loc)
    return ppl.item()

def load_documents(file):
    name, ext = os.path.splitext(file)
    if ext == ".pdf":
        from langchain.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file)
    elif ext == ".docx":
        from langchain.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(file)
    elif ext == ".txt":
        from langchain.document_loaders import TextLoader
        loader = TextLoader(file)
    else:
        st.write(f'Document format is not supported!')
        return None
    data = loader.load()
    return data

def chunk_data(data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = text_splitter.split_documents(data)
    return chunks

def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={'device': 'cpu'}
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

def create_conversation_chain(vector_store, pplx_api_key):
    llm = ChatPerplexity(api_key=pplx_api_key, model="sonar")
  # or another supported model
    memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory
    )
    return conversation_chain

def conversational_chat(query, chain):
    result = chain({"question": query, "chat_history": st.session_state['history']})
    st.session_state['history'].append((query, result["answer"]))
    return result["answer"]

def main():
    st.set_page_config(page_title="LLM Question-Answering Application", page_icon=":books:")
    st.subheader("LLM Question-Answering Application 🤖")

    pplx_api_key = os.getenv('PPLX_API_KEY')
    st.write(f"Currently used API key prefix: {pplx_api_key[:7]}")  # Debug print for API key prefix

    with st.expander("About the App"):
        st.markdown("""
            This is a Generative AI powered Question and Answering app that responds to questions about your uploaded file.
            Each response also shows its *Perplexity Score* (lower = more confident & fluent).
        """)

    # If no key loaded from environment, ask user
    if not pplx_api_key or pplx_api_key.strip() == "":
        pplx_api_key = st.sidebar.text_input('Enter your Perplexity API Key:', type='password')
        if pplx_api_key:
            os.environ['PPLX_API_KEY'] = pplx_api_key
        else:
            st.sidebar.warning("Please enter your Perplexity API Key.")
            return

    uploaded_file = st.sidebar.file_uploader('Upload a file:', type=['pdf', 'docx', 'txt'])
    if uploaded_file:
        with st.spinner('Processing'):
            bytes_data = uploaded_file.read()
            file_name = os.path.join("./", uploaded_file.name)
            with open(file_name, 'wb') as f:
                f.write(bytes_data)
            data = load_documents(file_name)
            if data:
                chunks = chunk_data(data)
                vector_store = create_vector_store(chunks)
                st.success('File uploaded, chunked and embedded successfully')
                
                try:
                    chain = create_conversation_chain(vector_store, pplx_api_key)
                except Exception as e:
                    if "Invalid API key" in str(e) or "Unauthorized" in str(e):
                        st.error("Perplexity Authentication failed: Invalid API Key. Please check your key.")
                        return
                    else:
                        raise e

                if 'history' not in st.session_state:
                    st.session_state['history'] = []

                if 'generated' not in st.session_state:
                    st.session_state['generated'] = ["Hello! Ask me anything about " + uploaded_file.name + " 🤗"]

                if 'past' not in st.session_state:
                    st.session_state['past'] = ["Hey! 👋"]

                response_container = st.container()
                container = st.container()

                with container:
                    with st.form(key='my_form', clear_on_submit=True):
                        user_input = st.text_input("Query:", placeholder="Ask me anything about your document", key='input')
                        submit_button = st.form_submit_button(label='Send')

                    if submit_button and user_input:
                        try:
                            output = conversational_chat(user_input, chain)
                            perplexity = calculate_perplexity(output)
                        except Exception as e:
                            if "Invalid API key" in str(e) or "Unauthorized" in str(e):
                                st.error("Perplexity Authentication failed during query. Please check your API key.")
                                return
                            else:
                                raise e
                        st.session_state['past'].append(user_input)
                        st.session_state['generated'].append(output + f"\n\n🔢 *Perplexity:* {perplexity:.2f}")

                if st.session_state['generated']:
                    with response_container:
                        for i in range(len(st.session_state['generated'])):
                            message(st.session_state["past"][i], is_user=True, key=str(i) + '_user')
                            message(st.session_state["generated"][i], key=str(i))

if __name__ == "__main__":
    main()
