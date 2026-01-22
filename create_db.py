from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Load text file
with open("documents/notes.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

documents = splitter.split_documents([
    Document(page_content=text)
])

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS vector store
db = FAISS.from_documents(documents, embeddings)
db.save_local("vector_db")

print("✅ Vector DB created successfully")
