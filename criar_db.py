import os
from dotenv import load_dotenv

# 1. Loaders (Integrações de comunidade)
from langchain_community.document_loaders import PyPDFDirectoryLoader

# 2. Splitters (Pacote específico de texto)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 3. Vector Store (Movido para community ou pacote próprio)
from langchain_community.vectorstores import Chroma

# 4. Modelos da OpenAI (Pacote específico da parceria)
from langchain_openai import OpenAIEmbeddings

load_dotenv()

PASTA_BASE = "base"

def cria_db():
    documentos = carregarDocumentos()
    chunks = dividirDocumentos(documentos)
    vetorizarChunks(chunks)

    
def carregarDocumentos():
    # Lógica para carregar os documentos
    carregadorDocumentos = PyPDFDirectoryLoader(PASTA_BASE)
    documentos = carregadorDocumentos.load()
    return documentos

def dividirDocumentos(documentos):
    # Lógica para dividir os documentos em chunks
    separadorDocumentos = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=500, length_function=len, add_start_index=True)

    chunks = separadorDocumentos.split_documents(documentos)
    return chunks

def vetorizarChunks(chunks):
    # Lógica para criar embeddings dos chunks
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), collection_name="base", persist_directory="./chroma_db")
    print("Vetorizar chunks concluído.")
    return db

if __name__ == "__main__":
    cria_db()