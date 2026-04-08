from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def biblioteca_inteligente_con_metricas():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    perfiles_test = ["Experto en Python y backend con 5 años de experiencia",
                     "Diseñador gráfico especializado en interfaces móviles",
                     "Gerente de proyectos con enfoque en metodologías ágiles",
                     "Analista de datos",
                     "Desarrollador frontend con experiencia en React",
                     "Camarero con experiencia sirviendo mesas"]
    vector_db = FAISS.from_texts(perfiles_test, embeddings)

    print("--- COMPARACIÓN DE DISTANCIAS SEMÁNTICAS ---")
    query_vacante = "Buscamos un programador para crear servidores y lógica de negocio"

    resultados = vector_db.similarity_search_with_score(query_vacante, k=3)

    print(f"Puesto vacante: '{query_vacante}'\n")
    print(f"{'Perfil candidato':<40} | {'Distancia (Menor es mejor)':<25}")
    print("-" * 70)

    for doc, score in resultados:
        print(f"{doc.page_content:<40} | {score:.4f}")

if __name__ == "__main__":
    biblioteca_inteligente_con_metricas()