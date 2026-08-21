from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

def setup_retriever(store_dir: str):
    print("[*] Conectando con Ollama (nomic-embed-text)...")
    
    # usar exactamente el mismo modelo de embeddings
    # que usamos para guardar los datos, para que las matemáticas coincidan.
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )
    
    print(f"[*] Cargando base de datos desde: {store_dir}/ ...")
    
    # Conectarse a la base de datos existente
    vector_store = Chroma(
        persist_directory=store_dir,
        embedding_function=embeddings
    )
    
    # Configurar el "Retriever"
    # search_kwargs={"k": 3} le dice a la BD que nos devuelva los 3 fragmentos
    # más relevantes (los vectores con mayor similitud del coseno).
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    print("[+] Retriever configurado y listo.\n")
    return retriever

