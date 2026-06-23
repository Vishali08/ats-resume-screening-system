import os
import pickle
import numpy as np
import pdfplumber
import faiss

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =====================================
# CONFIG
# =====================================

RESUME_FOLDER = "resumes"
DATA_FOLDER = "data"

os.makedirs(DATA_FOLDER, exist_ok=True)

print("\n🚀 Loading Embedding Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

# =====================================
# LOAD RESUMES
# =====================================

def load_resumes():

    resumes = {}

    for file in os.listdir(RESUME_FOLDER):

        if file.endswith(".pdf"):

            text = ""

            path = os.path.join(RESUME_FOLDER, file)

            try:

                with pdfplumber.open(path) as pdf:

                    for page in pdf.pages:

                        page_text = page.extract_text()

                        if page_text:
                            text += page_text + "\n"

                resumes[file] = text

                print(f"✅ Loaded: {file}")

            except Exception as e:

                print(f"❌ Error reading {file}: {e}")

    return resumes

# =====================================
# LOAD RESUMES
# =====================================

print("\n📄 Reading Resumes...")

all_resumes = load_resumes()

print(f"\nTotal Resumes: {len(all_resumes)}")

# =====================================
# CREATE CHUNKS
# =====================================

print("\n🔧 Creating Chunks...")

all_chunks = []
all_metadata = []

for resume_name, resume_text in all_resumes.items():

    chunks = splitter.split_text(resume_text)

    for chunk in chunks:

        all_chunks.append(chunk)
        all_metadata.append(resume_name)

print(f"Total Chunks: {len(all_chunks)}")

# =====================================
# CREATE EMBEDDINGS
# =====================================

print("\n🧠 Generating Embeddings...")

embeddings = model.encode(
    all_chunks,
    show_progress_bar=True
)

embeddings = np.array(
    embeddings,
    dtype=np.float32
)

faiss.normalize_L2(embeddings)

# =====================================
# BUILD FAISS
# =====================================

print("\n⚡ Building FAISS Index...")

index = faiss.IndexFlatIP(
    embeddings.shape[1]
)

index.add(embeddings)

print(
    f"FAISS Index Ready | Vectors: {index.ntotal}"
)

# =====================================
# SAVE INDEX
# =====================================

print("\n💾 Saving Files...")

faiss.write_index(
    index,
    os.path.join(DATA_FOLDER, "faiss_index.bin")
)

np.save(
    os.path.join(DATA_FOLDER, "chunks.npy"),
    np.array(all_chunks, dtype=object)
)

np.save(
    os.path.join(DATA_FOLDER, "metadata.npy"),
    np.array(all_metadata, dtype=object)
)

with open(
    os.path.join(DATA_FOLDER, "resumes.pkl"),
    "wb"
) as f:

    pickle.dump(all_resumes, f)

print("\n✅ Index Build Complete")
print("Files saved in /data folder")