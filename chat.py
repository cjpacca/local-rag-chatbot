import os
import argparse
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def format_docs(docs):
    # Función auxiliar para unir los párrafos encontrados en un solo string
    return "\n\n".join(doc.page_content for doc in docs)

def setup_rag_system(store_dir: str):
    print("[*] Inicializando el sistema RAG (Modo LCEL)...")

    # Conectar a la Base de Datos
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = Chroma(persist_directory=store_dir, embedding_function=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Inicializar el LLM local
    llm = ChatOllama(model="llama3", temperature=0)

    # 3. prompt
    system_prompt = (
        "Eres un asistente experto y preciso. "
        "Usa ÚNICAMENTE los siguientes fragmentos de contexto para responder a la pregunta. "
        "Si la respuesta no se encuentra en el contexto, di explícitamente: 'No tengo información sobre eso en mis documentos'. "
        "No inventes respuestas, no alucines y no uses conocimiento externo.\n\n"
        "Contexto:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])

    # Construir la cadena usando LCEL (Operador epipe '|' )
    # Esto define un flujo de datos secuencial y transparente
    rag_chain = (
        {
            "context": retriever | format_docs, 
            "question": RunnablePassthrough()
        }
        | prompt 
        | llm 
        | StrOutputParser()
    )

    print("[+] Sistema listo. ¡Puedes empezar a chatear!\n")
    return rag_chain, retriever

if __name__ == "__main__":
    # Configuración de los argumentos de terminal
    parser = argparse.ArgumentParser(description="Chatbot RAG Local.")
    parser.add_argument("--db", type=str, required=True, help="Ruta de la base de datos vectorial a consultar (ej. db_redes)")
    
    args = parser.parse_args()
    DB_DIR = args.db
    
    if not os.path.exists(DB_DIR):
        print(f"[!] No se encontró la base de datos '{DB_DIR}'. Ejecuta store.py primero indicando esta ruta.")
    else:
        chatbot, buscador = setup_rag_system(DB_DIR)
        
        print("="*50)
        print(f"🤖 ASISTENTE RAG INICIADO (Conectado a: {DB_DIR})")
        print("Escribe 'salir' o 'exit' para terminar.")
        print("="*50)
        
        while True:
            pregunta = input("\nTú: ")
            
            if pregunta.lower() in ['salir', 'exit', 'quit']:
                print("¡Hasta luego!")
                break
                
            if not pregunta.strip():
                continue
                
            print("IA: Pensando...\n")
            
            try:
                respuesta = chatbot.invoke(pregunta)
                print(f"🤖 {respuesta}\n")
                
                fuentes = buscador.invoke(pregunta)
                print("-" * 30)
                print("Fuentes consultadas:")
                for i, doc in enumerate(fuentes, 1):
                    # Al usar PyPDFDirectoryLoader, 'source' ahora contiene el nombre exacto del PDF
                    origen = doc.metadata.get('source', 'Desconocido')
                    pagina = doc.metadata.get('page', 'N/A')
                    print(f"  {i}. {os.path.basename(origen)} (Pág. {pagina})")
                print("-" * 30)
                
            except Exception as e:
                print(f"\n[Error] Ocurrió un problema: {e}")