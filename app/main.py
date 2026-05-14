from pdf_reader import extract_text_from_pdf

texto = extract_text_from_pdf("uploads/teste.pdf")

print(texto[:1000])

from pdf_reader import extract_text_from_pdf, split_text
from embeddings import create_embeddings, model
from vector_store import create_vector_store, search

text = extract_text_from_pdf("uploads/teste.pdf")

chunks = split_text(text)

embeddings = create_embeddings(chunks)

create_vector_store(embeddings, chunks)

query = "sobre o que esse PDF fala?"

query_embedding = model.encode(query)

results = search(query_embedding)

print(results)

from pdf_reader import extract_text_from_pdf, split_text
from embeddings import create_embeddings, model
from vector_store import create_vector_store, search
from chat import ask_ollama

text = extract_text_from_pdf("uploads/teste.pdf")

chunks = split_text(text)

embeddings = create_embeddings(chunks)

create_vector_store(embeddings, chunks)

question = input("Pergunta: ")

query_embedding = model.encode(question)

results = search(query_embedding)

context = "\n".join(results)

answer = ask_ollama(context, question)

print("\nRESPOSTA:\n")
print(answer)