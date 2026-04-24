# pip install python-dotenv langchain langchain-openai langchain-community langchain-chroma chromadb openai pypdf
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

CAMINHO_DATABASE = "chroma_db"

prompt_template = """Você é um assistente de pesquisa que ajuda a responder {pergunta} com base em uma base de conhecimento.
Use as seguintes informações para responder à pergunta:

{base_de_conhecimento}

Responda de forma clara e concisa. Se a informação não estiver disponível, diga que não sabe."""

def perguntar():
    pergunta = input("Digite sua pergunta: ")

    db = Chroma(collection_name="base", persist_directory=CAMINHO_DATABASE, embedding_function=OpenAIEmbeddings())
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=3)

    if len(resultados) == 0 or resultados[0][1] < 0.7:  # Verifica se a relevância é baixa
        print("Desculpe, não encontrei informações relevantes para responder à sua pergunta.")
        return
    
    texto_resultado = []

    for resultado in resultados:
        # print(f"Relevância: {resultado[1]:.2f} - Texto: {resultado[0].page_content[:200]}...")  # Exibe os primeiros 200 caracteres do conteúdo
        texto_resultado.append(resultado[0].page_content)

    base_de_conhecimento = "\n\n-----\n\n".join(texto_resultado)

    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"pergunta": pergunta, "base_de_conhecimento": base_de_conhecimento})

    modelo = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    resposta = modelo.invoke(prompt)
    print(f"Resposta: {resposta.content}")

perguntar()