import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def process_pdf(pdf_path: str):
    # validad existencia de archivo
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"No se encontro el archivo PDF en: {pdf_path}")
    
    print(f"[*] Cargando documento: {pdf_path}...")
    
    # Inicializar el cargador de LangChain
    loader = PyPDFLoader(pdf_path)
    
    # Extraer las paginas del PDF
    # Cada pagina se convierte en un objeto 'Document' con su text y metadata
    pages = loader.load()
    print(f"[+] Documento cargado exitosamente. Total de paginas: {len(pages)}")
    
    # Configurar el formateador de fragmentos (Chunking)
    # chunk_size: Tamanio maximo de caracteres por fragmento (~250 palabras)
    # chunk_overlap: Cuantos caracteres se repiten entre fragmentos contiguos
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        is_separator_regex=False,
    )
    
    print("[*] Dividiendo el texto en fragmentos (chunks)...")
    
    # Ejecutar la división sobre los documentos cargados
    chunks = text_splitter.split_documents(pages)
    print(f"[+] Proceso completado. Se generaron {len(chunks)} fragmentos.")
    
    return chunks

