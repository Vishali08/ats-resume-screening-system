import pickle
import time
import faiss
import ollama
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# =====================================
# LOAD MODEL
# =====================================

print("\n🚀 Loading Embedding Model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

# =====================================
# LOAD SAVED FILES
# =====================================

print("\n📂 Loading Saved Index...")

index = faiss.read_index("data/faiss_index.bin")

all_chunks = np.load(
    "data/chunks.npy",
    allow_pickle=True
).tolist()

all_metadata = np.load(
    "data/metadata.npy",
    allow_pickle=True
).tolist()

with open("data/resumes.pkl", "rb") as f:
    all_resumes = pickle.load(f)

print("✅ Index Loaded")
print(f"Total Chunks : {len(all_chunks)}")
print(f"Total Resumes: {len(all_resumes)}")

# =====================================
# SKILL EXTRACTION
# =====================================

def extract_skills_llm(jd):

    prompt = f"""
You are an expert recruitment assistant.

Analyze the Job Description and identify all important skills,
competencies, tools, technologies, qualifications, domain knowledge,
and professional requirements relevant to the role.

Include both:
- Mandatory requirements
- Preferred requirements

Do not categorize the skills.

Return ONLY a comma-separated list.

Job Description:
{jd}
"""

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]

# =====================================
# SEARCH TOP RESUMES
# =====================================

def search_resumes(query):

    q_emb = model.encode([query])

    q_emb = np.array(
        q_emb,
        dtype=np.float32
    )

    faiss.normalize_L2(q_emb)

    scores, indices = index.search(
        q_emb,
        50
    )

    resume_scores = {}

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        resume_name = all_metadata[idx]

        resume_scores.setdefault(
            resume_name,
            []
        ).append(score)

    final = []

    for resume, vals in resume_scores.items():

        avg_score = sum(vals) / len(vals)

        final.append(
            (
                resume,
                avg_score * 100
            )
        )

    return sorted(
        final,
        key=lambda x: x[1],
        reverse=True
    )
# =====================================
# JOB DESCRIPTION
# =====================================

print("\n" + "=" * 60)
print("📌 Paste Job Description")
print("Type END on a new line when finished:\n")

lines = []

while True:

    line = input()

    if line.strip().upper() == "END":
        break

    lines.append(line)

jd = "\n".join(lines)

print("\n🔍 Extracting skills...")

skills = extract_skills_llm(jd)

print(skills)

results = search_resumes(jd)

print("\n🏆 TOP CANDIDATES")
print("=" * 60)

for i, (resume, score) in enumerate(
    results[:5],
    start=1
):

    print(
        f"{i}. {resume} → {score:.2f}%"
    )

top_candidates = dict(results[:5])

# =====================================
# BUILD TOP-5 INDEX
# =====================================

print(
    "\n⚡ Building Candidate Index..."
)

top_chunks = []
top_metadata = []

for resume_name in top_candidates.keys():

    chunks = splitter.split_text(
        all_resumes[resume_name]
    )

    for chunk in chunks:

        top_chunks.append(chunk)
        top_metadata.append(resume_name)

top_embeddings = model.encode(
    top_chunks,
    show_progress_bar=False
)

top_embeddings = np.array(
    top_embeddings,
    dtype=np.float32
)

faiss.normalize_L2(
    top_embeddings
)

top_index = faiss.IndexFlatIP(
    top_embeddings.shape[1]
)

top_index.add(top_embeddings)

print("✅ Candidate Index Ready")

# =====================================
# CHAT LOOP
# =====================================

print(
    "\n💬 Chat with ATS"
)
print(
    "Type 'exit' to stop\n"
)

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    # ==========================
    # JD + QUESTION RETRIEVAL
    # ==========================

    search_query = f"""
    JOB DESCRIPTION:
    {jd}

    QUESTION:
    {question}
    """

    q_emb = model.encode(
        [search_query]
    )

    q_emb = np.array(
        q_emb,
        dtype=np.float32
    )

    faiss.normalize_L2(q_emb)

    scores, indices = top_index.search(
        q_emb,
        20
    )

    context = ""

    used_chunks = set()

    for idx in indices[0]:

        chunk = top_chunks[idx]

        if chunk in used_chunks:
            continue

        used_chunks.add(chunk)

        candidate = top_metadata[idx]

        context += f"""

CANDIDATE: {candidate}

{chunk}

----------------------------------

"""

    # ==========================
    # PROMPT
    # ==========================

    prompt = f"""
JOB DESCRIPTION:

{jd}

--------------------------------

SHORTLISTED CANDIDATES:

{context}

--------------------------------

QUESTION:

{question}

RULES:

1. Use ONLY information explicitly present in the provided resume data.

2. Do NOT invent, assume, estimate, infer, or hallucinate information.

3. If evidence is unavailable, clearly state that.

4. Support conclusions using resume evidence.

5. Compare only the provided candidates.

6. Separate:
   - Resume Facts
   - Recruiter Assessment

7. Consider the Job Description when evaluating candidates.

8. Do not mention candidates outside the shortlist.

9. Answer only the question asked.

10. Be evidence-driven and recruiter-focused.
"""
    print("\nSending request to Ollama...")

    start = time.time()

    try:

        response = ollama.chat(
            model="llama3.2",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        end = time.time()

        print(
            f"\n⏱ Time Taken: {end-start:.2f} sec"
        )

        print("\nATS:")
        print(
            response["message"]["content"]
        )

    except Exception as e:

        print("\nERROR:", e)

    print("\n" + "-" * 70)