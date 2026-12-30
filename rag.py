
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load environment variables
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY missing in .env file")

client = Groq(api_key=API_KEY)


# PDF file
PDF_PATH = Path(__file__).parent / "knowledge.pdf"


# Read PDF
def load_pdf():

    if not PDF_PATH.exists():
        raise FileNotFoundError("knowledge.pdf not found!")

    reader = PdfReader(str(PDF_PATH))

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    if not text.strip():
        raise ValueError("No readable text found in PDF!")

    return text


# Split text into chunks
def split_text(text, chunk_size=1000, overlap=200):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Create searchable PDF knowledge
print("Loading PDF...")

pdf_text = load_pdf()

chunks = split_text(pdf_text)

print(f"PDF loaded successfully!")
print(f"Total chunks: {len(chunks)}")


# Create TF-IDF search system
vectorizer = TfidfVectorizer(
    stop_words="english"
)

document_vectors = vectorizer.fit_transform(chunks)


# Retrieve relevant information
def search_pdf(question, top_k=4):

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()

    best_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in best_indices:

        if scores[index] > 0:
            results.append(chunks[index])

    return "\n\n".join(results)


# Ask Groq AI
def ask_agent(question):

    context = search_pdf(question)

    if not context:
        return "I could not find relevant information in the PDF."

    prompt = f"""
You are a helpful PDF-based AI assistant.

Answer the user's question using only the
provided PDF context.

If the answer is not available in the PDF,
clearly say that the information is not
available in the provided document.

Do not invent information.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

Give a clear and understandable answer.
"""

    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.3,
        max_tokens=1024
    )

    return response.choices[0].message.content


# Run PDF agent
if __name__ == "__main__":

    print("\n================================")
    print("       PDF AI AGENT")
    print("================================")

    print("Ask questions about your PDF.")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Agent stopped. Goodbye!")
            break

        if not question:
            continue

        try:

            answer = ask_agent(question)

            print("\nAI Agent:", answer)
            print()

        except Exception as error:

            print("\nError:", error)
