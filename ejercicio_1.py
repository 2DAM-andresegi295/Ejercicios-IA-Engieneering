import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
# Asegurate de que en tu .env la variable se llame GOOGLE_API_KEY
api_key = os.getenv("GOOGLE_API_KEY")


def traductor_jerga_tecnica():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    system_msg = (
        "Eres un traductor tecnico experto. "
        "Explicas errores de programacion complejos de forma sencilla y adaptada "
        "al nivel del publico indicado. "
        "Si el publico es infantil o poco tecnico, usa analogias faciles de entender. "
        "Tu respuesta siempre debe incluir una explicacion y despues una solucion "
        "en una sola linea de codigo."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            (
                "human",
                "Explica el error tecnico '{error_tecnico}' para un "
                "'{nivel_del_publico}'. Despues propone una solucion en una sola "
                "linea de codigo.",
            ),
        ]
    )

    chain = prompt | llm

    error_ejemplo = "NullPointerException"
    publico_ejemplo = "CEO con prisa"

    print("--- Traduciendo error tecnico con Gemini... ---\n")
    respuesta = chain.invoke(
        {
            "error_tecnico": error_ejemplo,
            "nivel_del_publico": publico_ejemplo,
        }
    )

    print(respuesta.content)


if __name__ == "__main__":
    traductor_jerga_tecnica()
