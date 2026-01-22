from flask import Flask, render_template, request, jsonify
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline

app = Flask(__name__)

# ----------------------
# Load Embeddings + DB
# ----------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "vector_db",
    embeddings,
    allow_dangerous_deserialization=True
)

# ----------------------
# STRONG INSTRUCTION LLM
# ----------------------
qa_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",   # ✅ IMPORTANT
    max_new_tokens=256,
    temperature=0
)

# ----------------------
# Routes
# ----------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    user_query = request.json.get("question")

    docs = db.similarity_search(user_query, k=3)

    if not docs:
        return jsonify({"answer": "Answer not found in documents."})

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say exactly:
"Answer not found in documents."

Context:
{context}

Question:
{user_query}

Answer:
"""

    result = qa_pipeline(prompt)[0]["generated_text"]

    return jsonify({"answer": result.strip()})

if __name__ == "__main__":
    app.run(debug=True)
