import os
import sys
from dotenv import load_dotenv
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import create_retriever_tool, tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def consultar_calendario_examenes(modulo: str | None = None) -> str:
    calendario = {
        "Proyecto Web": "15 de junio",
        "Desarrollo Web": "20 de mayo",
        "Bases de Datos": "22 de mayo",
        "Programación": "18 de mayo",
    }
    if modulo:
        resultado = calendario.get(modulo.strip(), None)
        if resultado:
            return f"El examen/fecha clave de '{modulo}' es: {resultado}"
        else:
            return (
                "No tengo una fecha concreta para ese módulo en el calendario. Fechas disponibles: "
                + ", ".join([f"{k}: {v}" for k, v in calendario.items()])
            )
    return "Calendario de fechas clave: " + ", ".join([f"{k}: {v}" for k, v in calendario.items()])

# Crear una herramienta explícita a partir de la función para que AgentExecutor la acepte
consultar_calendario_examenes_tool = tool(consultar_calendario_examenes, description=(
    "Devuelve fechas clave de exámenes y plazos. 'modulo' puede ser el nombre del módulo para filtrar."
))


def configurar_agente():
    if not os.path.exists("normativa"):
        os.makedirs("normativa")
        print("Crea la carpeta 'normativa' y pon tus PDFs dentro.")
        return None

    sys.stdout.write("--- Indexando normativa... ")
    sys.stdout.flush()

    loader = PyPDFDirectoryLoader("normativa/")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(chunks, embeddings)

    retriever = vector_db.as_retriever(search_kwargs={"k": 8})

    buscador = create_retriever_tool(
        retriever=retriever,
        name="buscador_normativa",
        description=(
            "Usar para consultas que requieran buscar información oficial en los PDFs: "
            "horarios, horas por módulo, normativa y citas textuales. No usar para fechas de examen o plazos personales."
        ),
    )

    herramientas = [buscador, consultar_calendario_examenes_tool]

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0,
        max_output_tokens=600,
        max_retries=2,
    )

    system_msg = (
        "Eres un asistente educativo. Los archivos PDF cargados desde la carpeta 'normativa' constituyen 'la guía' del curso. "
        "Si el usuario pide información 'de la guía' o 'de la normativa', debes usar obligatoriamente la herramienta 'buscador_normativa'. "
        "Si la pregunta se refiere a fechas, plazos o exámenes, debes usar la herramienta 'consultar_calendario_examenes'. "
        "Antes de ejecutar una herramienta, indica explícitamente cuál vas a usar. Cuando uses 'buscador_normativa', devuelve siempre la cita textual encontrada y la página donde la localizaste usando el metadato doc.metadata['page'] (las páginas empiezan en 0)."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, herramientas, prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=herramientas,
        verbose=True,
        handle_parsing_errors=True,
    )

    history = ChatMessageHistory()

    return RunnableWithMessageHistory(
        agent_executor,
        lambda session_id: history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )


def limpiar_respuesta(salida_raw):
    if isinstance(salida_raw, list):
        texto = ""
        for item in salida_raw:
            if isinstance(item, dict) and 'text' in item:
                texto += item['text']
            elif isinstance(item, str):
                texto += item
        return texto
    return str(salida_raw)


def demo_interactiva():
    asistente = configurar_agente()
    if not asistente:
        return

    print("\n" + "=" * 40)
    print("AGENTE AUTÓNOMO: BUSCADOR + CALENDARIO")
    print("Escribe 'salir' para finalizar")
    print("" + "=" * 40 + "\n")

    config = {"configurable": {"session_id": "sesion_docente"}}

    while True:
        usuario = input("Tú: ")
        if usuario.lower() in ["salir", "exit"]:
            break
        try:
            response = asistente.invoke({"input": usuario}, config=config)
            respuesta_final = limpiar_respuesta(response["output"])
            print(f"Asistente: {respuesta_final}\n")
        except Exception as e:
            print(f"Error en la comunicación: {e}")


if __name__ == "__main__":
    demo_interactiva()

