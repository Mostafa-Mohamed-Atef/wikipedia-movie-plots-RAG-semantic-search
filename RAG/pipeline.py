import os
from groq import Groq
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.docstore.document import Document

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("wiki_movie_plots_deduped.csv")
# Keep only relevant columns
df = df[["Title", "Release Year", "Director", "Genre", "Plot"]].dropna()

# -----------------------------
# 2. BUILD THE KNOWLEDGE BASE
# -----------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)

documents = []
for _, row in df.iterrows():
    chunks = text_splitter.split_text(row["Plot"])
    for chunk in chunks:
        documents.append({
            "text": chunk,
            "metadata": {
                "title": row["Title"],
                "year": row["Release Year"],
                "director": row["Director"],
                "genre": row["Genre"]
            }
        })

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    documents=[Document(page_content=d["text"], metadata=d["metadata"]) for d in documents],
    embedding=embedding_model,
    persist_directory="./movie_plots_db"
)
vectorstore.persist()


def retrieve_relevant_plots(query, k=5):
    results = vectorstore.similarity_search_with_score(query, k=k)
    return results  # list of (Document, score)


def build_prompt(query, retrieved_docs):
    context = "\n\n".join([
        f"Movie: {doc.metadata['title']} ({doc.metadata['year']})\nGenre: {doc.metadata['genre']}\nPlot excerpt: {doc.page_content}"
        for doc, _ in retrieved_docs
    ])
    prompt = f"""You are a movie expert. Use the following plot excerpts to answer the user's query.
If the answer is not in the excerpts, say "I don't have enough information."

User query: {query}

Relevant plot excerpts:
{context}

Answer:"""
    return prompt


# -----------------------------
# 3. SET UP THE LLM (GROQ)
# -----------------------------

# The GROQ_API_KEY should be set in your environment variables
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


# -----------------------------
# 4. ANSWER QUERIES WITH RAG
# -----------------------------
def answer_query(query):
    docs = retrieve_relevant_plots(query, k=4)
    prompt = build_prompt(query, docs)
    response = client.chat.completions.create(
        model="llama3-8b-8192", 
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response.choices[0].message.content, docs


# -----------------------------
# 5. TEST THE RAG PIPELINE
# -----------------------------
if __name__ == "__main__":
    test_query = "What happens in the movie The Matrix?"
    print(f"Query: {test_query}\n")
    
    answer, docs = answer_query(test_query)
    
    print("Answer:")
    print(answer)
    print("\n" + "="*40 + "\n")
    print("Retrieved Documents Context:")
    for i, (doc, score) in enumerate(docs):
        print(f"\nDocument {i+1} (Score: {score:.4f}):")
        print(f"Movie: {doc.metadata['title']} ({doc.metadata['year']})")
        print(f"Excerpt: {doc.page_content[:150]}...")