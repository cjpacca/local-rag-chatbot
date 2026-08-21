*🌐 [Read in English](README.md)*

# Local RAG Chatbot con LangChain y Ollama

Un sistema de **Generación Aumentada por Recuperación (RAG)** 100% local, privado y autónomo. El proyecto permite indexar directorios enteros de archivos PDF (libros, guías de estudio, manuales) y realizar consultas en lenguaje natural mediante una interfaz de consola interactiva. 

El sistema utiliza **álgebra lineal y geometría de espacio vectorial** para recuperar los fragmentos más relevantes y forzar al modelo de lenguaje (LLM) a responder estrictamente bajo el contexto proporcionado, mitigando las alucinaciones.

## 🚀 Arquitectura del Sistema

El flujo de la información se divide en dos módulos independientes basados en **LCEL (LangChain Expression Language)**:
1. **Data Ingestion (`store.py`):** Escanea un directorio de documentos, extrae el texto, aplica técnicas de fragmentación (*chunking*) semántica, genera embeddings de 768 dimensiones y construye un índice espacial persistente en disco.
2. **Retrieval & Generation (`chat.py`):** Transforma la pregunta del usuario en un vector conceptual, realiza una búsqueda de similitud por coseno, inyecta el contexto en un prompt con reglas de restricción estrictas y delega la respuesta a un LLM local.

## 🛠️ Tecnologías Utilizadas

- **Lenguaje:** Python 3
- **Orquestador:** LangChain / LangChain Core (Sintaxis de tuberías LCEL)
- **Base de Datos Vectorial:** ChromaDB (Persistencia local en disco)
- **Modelos Locales (vía Ollama):**
  - Embeddings: `nomic-embed-text`
  - LLM (Cerebro): `llama3` (8B)

## 📦 Instalación y Configuración

### 1. Clonar el repositorio y configurar el entorno
```bash
git clone [https://github.com/cjpacca/local-rag-chatbot.git](https://github.com/cjpacca/local-rag-chatbot.git)
cd local-rag-chatbot

# Crear y activar entorno virtual
python3 -m venv venv
source venv/bin/activate  # En Windows: .\venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Configurar Modelos Locales (Ollama)
Asegúrate de tener Ollama instalado y corriendo en tu sistema, luego descarga los pesos de los modelos:

```bash
ollama pull nomic-embed-text
ollama pull llama3
```

### Modo de Uso
El sistema está diseñado de manera modular. Puedes indexar diferentes temas en bases de datos independientes pasando argumentos desde la terminal.

#### Paso 1: Indexar una carpeta de PDFs
Crea una carpeta con tus documentos (ej. mis_guias) e indexa su contenido:
```bash
python store.py --docs mis_guias --db db_guias
```
#### Paso 2: Iniciar el chat interactivo
Conéctate a la base de datos específica que deseas consultar:
```bash
python chat.py --db db_guias
```

Desarrollado de forma local con fines académicos y de privacidad de datos.