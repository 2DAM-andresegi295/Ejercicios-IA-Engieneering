import os
import time
from dotenv import load_dotenv
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")


def run_detective():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    archivo = os.path.join(
        base_dir, "Rivas-Guia_basica_uso_inteligencia_artificial_generativa_2025.pdf"
    )

    if not os.path.exists(archivo):
        print(f"Error: No se encuentra {archivo}")
        return

    loader = PyPDFLoader(archivo)
    docs = loader.load()

    splitter_a = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
    chunks_a = splitter_a.split_documents(docs)
    vector_store_prueba_a = FAISS.from_documents(chunks_a, embeddings)

    splitter_b = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
    chunks_b = splitter_b.split_documents(docs)
    vector_store_prueba_b = FAISS.from_documents(chunks_b, embeddings)

    prompt = ChatPromptTemplate.from_template(
        """
        Utiliza el siguiente contexto para responder a la pregunta del usuario.
        Si la respuesta no está literal, intenta deducirla basándote en la información disponible.
        Si el contexto no tiene absolutamente nada que ver, indica qué temas se tratan en el texto.

        IMPORTANTE: Al final de la respuesta, indica explícitamente en qué páginas del PDF encontraste la información usada
        (usa los metadatos de los fragmentos). Ten en cuenta que las páginas en los metadatos suelen empezar en 0.

        Contexto: {context}
        Pregunta: {input}
        """
    )

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)

    rag_a = create_retrieval_chain(vector_store_prueba_a.as_retriever(), combine_docs_chain)
    rag_b = create_retrieval_chain(vector_store_prueba_b.as_retriever(), combine_docs_chain)

    pregunta = "¿Qué es un KPI y pon un ejemplo de la guía?"

    print("\n--- Prueba A: chunk_size=100, chunk_overlap=0 (trozos minúsculos) ---")
    t0 = time.perf_counter()
    response_a = rag_a.invoke({"input": pregunta})
    t1 = time.perf_counter()
    time_a = t1 - t0

    print(f"Pregunta: {pregunta}")
    print("\n" + "=" * 60)
    print("CONTEXTO RECUPERADO (Prueba A)")
    print("=" * 60)
    for i, doc in enumerate(response_a["context"]):
        page = doc.metadata.get("page", "N/A")
        print(f"\nFRAGMENTO {i+1} (Página {page}):")
        print("-" * 30)
        print(doc.page_content)
        print("-" * 30)

    print("\n" + "=" * 60)
    print("RESPUESTA FINAL DE LA IA (Prueba A)")
    print("=" * 60)
    print(response_a.get("answer", "(sin respuesta)"))
    print(f"Tiempo de respuesta (segundos): {time_a:.3f}")
    ans_a = response_a.get("answer", "").lower()
    coherente_a = "kpi" in ans_a
    print(f"¿La respuesta contiene 'KPI'?: {coherente_a}")
    print(f"Número de fragmentos recuperados: {len(response_a.get('context', []))}")

    print("\n--- Prueba B: chunk_size=5000, chunk_overlap=500 (trozos enormes) ---")
    t0 = time.perf_counter()
    response_b = rag_b.invoke({"input": pregunta})
    t1 = time.perf_counter()
    time_b = t1 - t0

    print(f"Pregunta: {pregunta}")
    print("\n" + "=" * 60)
    print("CONTEXTO RECUPERADO (Prueba B)")
    print("=" * 60)
    for i, doc in enumerate(response_b["context"]):
        page = doc.metadata.get("page", "N/A")
        print(f"\nFRAGMENTO {i+1} (Página {page}):")
        print("-" * 30)
        print(doc.page_content)
        print("-" * 30)

    print("\n" + "=" * 60)
    print("RESPUESTA FINAL DE LA IA (Prueba B)")
    print("=" * 60)
    print(response_b.get("answer", "(sin respuesta)"))
    print(f"Tiempo de respuesta (segundos): {time_b:.3f}")
    ans_b = response_b.get("answer", "").lower()
    coherente_b = "kpi" in ans_b
    print(f"¿La respuesta contiene 'KPI'?: {coherente_b}")
    print(f"Número de fragmentos recuperados: {len(response_b.get('context', []))}")

    print("\n--- ANÁLISIS RÁPIDO ---")
    print(f"Tiempo Prueba A: {time_a:.3f}s | Prueba B: {time_b:.3f}s")
    if time_b > time_a:
        print("Prueba B tardó más en responder (esperado si los fragmentos son muy largos).")
    else:
        print("Prueba B no tardó más en esta ejecución.")

    if coherente_a and not coherente_b:
        print("En este caso la Prueba A parece contener la palabra KPI mientras que la B no; revisa los fragmentos impresos.")
    elif coherente_b and not coherente_a:
        print("En este caso la Prueba B parece contener la palabra KPI mientras que la A no; revisa los fragmentos impresos.")
    else:
        print("Ambas pruebas parecen (o no) incluir la palabra 'KPI' en la respuesta. Haz un análisis manual de coherencia y 'paja' en los fragmentos.")


if __name__ == "__main__":
    run_detective()