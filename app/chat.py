import requests

def ask_ollama(context, question):
    prompt = f"""
    Responda usando apenas o contexto abaixo.

    CONTEXTO:
    {context}

    PERGUNTA:
    {question}
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )

    data = response.json()

    return data["response"]