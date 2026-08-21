import os
import argparse
import warnings

# Esto ocultará la advertencia de obsolescencia para que tu consola quede limpia
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

def process_directory(directory_path: str):
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"La carpeta '{directory_path}' no existe.")
    
    print(f"[*] Escaneando PDFs en la carpeta: {directory_path}...")
    loader = PyPDFDirectoryLoader(directory_path)
    pages = loader.load()
    
    if not pages:
        raise ValueError("No se encontraron PDFs o están vacíos.")
        
    print(f"[+] Se cargaron {len(pages)} páginas en total.")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        is_separator_regex=False,
    )
    
    chunks = text_splitter.split_documents(pages)
    print(f"[+] Texto dividido en {len(chunks)} fragmentos.")
    return chunks

def create_vector_store(docs_dir: str, store_dir: str):
    chunks = process_directory(docs_dir)
    
    print("[*] Generando embeddings con Ollama y guardando en ChromaDB...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=store_dir
    )
    print(f"[+] ¡Base de datos creada exitosamente en '{store_dir}'!")

if __name__ == "__main__":
    print("[*] Arrancando script de almacenamiento...") # Mensaje de control
    
    parser = argparse.ArgumentParser(description="Ingesta de PDFs y creación de Base de Datos Vectorial.")
    parser.add_argument("--docs", type=str, required=True, help="Ruta a la carpeta con los PDFs")
    parser.add_argument("--db", type=str, required=True, help="Nombre de la carpeta para la base de datos")
    
    args = parser.parse_args()
    
    try:
        create_vector_store(args.docs, args.db)
    except Exception as e:
        print(f"\n[Error] {e}")