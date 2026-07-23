import chromadb
from sentence_transformers import SentenceTransformer
from google import genai


embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
gemini = genai.Client(api_key="Gemini API KEY")

chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(name="ecommerce_rag")

POLICY_DOCUMENTS = [
    {
        "id": "return_policy_1",
        "text": (
            "Customers can return eligible products within 30 days of delivery. "
            "Products must be unused, undamaged, and in original packaging. "
            "Digital products, opened personal care items, and perishable goods "
            "are not eligible for return."
        ),
        "metadata": {"category": "returns", "source": "return_policy"}
    },
    {
        "id": "refund_policy_1",
        "text": (
            "Refunds are processed after the returned product passes quality check. "
            "Refunds to cards, UPI, and net banking usually take 5 to 7 business days. "
            "COD refunds require bank details and may take 7 to 10 business days."
        ),
        "metadata": {"category": "refunds", "source": "refund_policy"}
    },
    {
        "id": "shipping_policy_1",
        "text": (
            "Standard shipping takes 3 to 5 business days. "
            "Express shipping takes 1 to 2 business days. "
            "Orders above 999 rupees are eligible for free standard shipping."
        ),
        "metadata": {"category": "shipping", "source": "shipping_policy"}
    },
    {
        "id": "warranty_policy_1",
        "text": (
            "Electronics come with a 1-year manufacturer warranty. "
            "Warranty covers manufacturing defects only. "
            "Dead-on-arrival products must be reported within 7 days of delivery."
        ),
        "metadata": {"category": "warranty", "source": "warranty_policy"}
    },
    {
        "id": "cancellation_policy_1",
        "text": (
            "Customers can cancel an order before it is shipped. "
            "Once shipped, cancellation is not allowed."
        ),
        "metadata": {"category": "cancellation", "source": "cancellation_policy"}
    }
]

ids = [doc['id'] for doc in POLICY_DOCUMENTS]
text = [doc['text'] for doc in POLICY_DOCUMENTS]
metadatas = [doc['metadata'] for doc in POLICY_DOCUMENTS]

embeddings = embedding_model.encode(text, convert_to_numpy=True).tolist()

result =collection.upsert(
    ids=ids,
    metadatas=metadatas,
    documents=text,
    embeddings=embeddings
)

print("Documents stored successfully")


def retrieve_documents(query, top_k=3):
    query_embedding = embedding_model.encode([query], convert_to_numpy=True).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )
    return results["documents"][0]


def generate_answer(query, docs):
    context = "\n".join(docs)

    prompt = f"""
You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Questions:  
{query}
Answer:
"""
    response = gemini.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )
    return response.text


def main():
    user_query = "how long does it take to for a refund to process"
    docs = retrieve_documents(user_query)
    answer = generate_answer(user_query, docs)

    print("Question:", user_query)
    print("Answer:", answer)


if __name__ == "__main__":
    main()