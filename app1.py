import pickle
import time
import faiss
import json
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

def extract_jd_data(jd):

    prompt = f"""
You are an ATS parser.

Extract the following information from the Job Description.

Return ONLY valid JSON.

Format:

{{
    "skills": [],
    "experience": "",
    "education": [],
    "certifications": []
}}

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


import json


def extract_resume_data(resume_text):

    prompt = f"""
You are an ATS Resume Parser.

Extract ALL candidate information from the resume.

Return ONLY valid JSON.

Format:

{{
    "name": "",
    "email": "",
    "phone": "",
    "linkedin": "",
    "skills": [],
    "experience_years": 0,
    "education": [],
    "certifications": [],
    "projects": [],
    
}}

IMPORTANT RULES:

1. Extract ONLY the candidate's full personal name.
2. Do NOT return job titles as the name.
3. Do NOT return company names as the name.
4. Extract email if present.
5. Extract phone number if present.
6. Extract LinkedIn URL if present.
7. Extract portfolio URL if present.
8. Extract current/latest designation.
9. Calculate total years of professional experience.
10. Extract major technical/business skills.
11. Extract education details.
12. Extract certifications.
13. Extract important projects.
14. Return valid JSON only.
15. If a field is unavailable, return empty string "" or [].

Resume:

{resume_text}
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

    try:

        content = response["message"]["content"]

        start = content.find("{")
        end = content.rfind("}") + 1

        content = content[start:end]

        return json.loads(content)

    except Exception as e:

        print(f"Resume Parsing Error: {e}")

        return {
            "name": "",
            "email": "",
            "phone": "",
            "linkedin": "",
            "skills": [],
            "experience_years": 0,
            "education": [],
            "certifications": [],
            "projects": []
           
        }
    
def skill_match_score(
    jd_skills,
    candidate_skills
):

    if not jd_skills:
        return 0

    matched = 0

    candidate_text = " ".join(
        candidate_skills
    ).lower()

    for skill in jd_skills:

        skill = skill.lower()

        if skill in candidate_text:
            matched += 1

    return round(
        (matched / len(jd_skills)) * 100,
        2
    )


# =====================================
# EXPERIENCE MATCH SCORE
# =====================================

import re

def experience_match_score(
    jd_experience,
    candidate_experience
):

    if not jd_experience:
        return 0

    try:

        nums = re.findall(
            r"\d+",
            jd_experience
        )

        if len(nums) >= 2:

            min_exp = int(nums[0])
            max_exp = int(nums[1])

        elif len(nums) == 1:

            min_exp = int(nums[0])
            max_exp = min_exp

        else:
            return 0

        if min_exp <= candidate_experience <= max_exp:
            return 100

        elif candidate_experience > max_exp:

            diff = candidate_experience - max_exp

            if diff <= 2:
                return 90
            elif diff <= 5:
                return 75
            else:
                return 60

        else:

            diff = min_exp - candidate_experience

            if diff <= 1:
                return 70
            elif diff <= 2:
                return 50
            else:
                return 20

    except:
        return 0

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

print("\n🔍 Extracting JD Information...")

jd_data_raw = extract_jd_data(jd)

print("\nJD DATA:")
print(jd_data_raw)

try:

    cleaned = jd_data_raw.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1

    cleaned = cleaned[start:end]

    jd_data = json.loads(cleaned)

except Exception as e:

    print("\nJSON ERROR:")
    print(e)

    jd_data = {
        "skills": [],
        "experience": "",
        "education": [],
        "certifications": []
    }

print("\nPARSED JD:")
print(jd_data)

print("\nJD DATA:")
print(jd_data)

search_query = f"""
JOB DESCRIPTION:
{jd}

JD DATA:
{jd_data}
"""

results = search_resumes(search_query)

print("\n🏆 TOP CANDIDATES")
print("=" * 60)

for i, (resume, score) in enumerate(
    results[:5], # change this 
    start=1
):

    print(
        f"{i}. {resume} → {score:.2f}%"
    )

top_candidates = dict(results[:10])

print("\n📋 Building Candidate Profiles...")

candidate_profiles = {}

for candidate in top_candidates.keys():

    print(f"Processing: {candidate}")

    try:

        resume_data = extract_resume_data(
            all_resumes[candidate]
        )

        candidate_profiles[candidate] = resume_data

    except Exception as e:

        print(f"Error processing {candidate}: {e}")

print("✅ Candidate Profiles Ready")

print("\n📊 ATS SCORES\n")

for candidate, profile in candidate_profiles.items():

    skill_score = skill_match_score(
        jd_data["skills"],
        profile["skills"]
    )

    exp_score = experience_match_score(
        jd_data["experience"],
        profile["experience_years"]
    )

    ats_score = (
        skill_score * 0.7 +
        exp_score * 0.3
    )

    profile["skill_score"] = skill_score
    profile["experience_score"] = exp_score
    profile["ats_score"] = round(
        ats_score,
        2
    )

    print(
        f"{candidate}"
        f" -> Skill: {skill_score}%"
        f" | Experience: {exp_score}%"
        f" | ATS: {ats_score:.2f}%"
    )

print("\nATS PARSED DATA\n")

for candidate, data in candidate_profiles.items():

    print("=" * 80)
    print(candidate)
    print("=" * 80)

    print(data)

    print("\n")


# =====================================
# ATS RE-RANKING
# =====================================

print("\n🏆 ATS FINAL RANKING")

print("=" * 60)


ats_ranked = sorted(
    candidate_profiles.items(),
    key=lambda x: x[1]["ats_score"],
    reverse=True
)

for i, (candidate, profile) in enumerate(
    ats_ranked[:5],
    start=1
):

    print(
        f"{i}. {candidate} -> ATS Score: {profile['ats_score']:.2f}%"
    )
    import pandas as pd

export_data = []

fexport_data = []

for candidate, profile in ats_ranked[:5]:

    export_data.append({

        "Resume File": candidate,

        "Candidate Name": profile.get("name", "N/A"),


        "Phone": profile.get(
            "phone",
            "N/A"
        ),

        "Email": profile.get(
            "email",
            "N/A"
        ),

        "LinkedIn": profile.get(
            "linkedin",
            "N/A"
        ),

    

        "Skills": ", ".join(
            profile.get("skills", [])
        ),

        "Experience Years": profile.get(
            "experience_years",
            0
        ),

        "ATS Score": profile.get(
            "ats_score",
            0
        ),

        "Response": ""

    })

df = pd.DataFrame(export_data)

df.to_excel(
    "top_candidates.xlsx",
    index=False
)

print("\n📁 Excel exported: top_candidates.xlsx")

top_candidates = {
    candidate: profile
    for candidate, profile in ats_ranked[:5]
}

candidate_map = {}

for i, (candidate, profile) in enumerate(
    ats_ranked[:5],
    start=1
):
    candidate_map[f"candidate {i}"] = candidate

print("\nCandidate Mapping:")
print(candidate_map)
# =====================================
# BUILD TOP-5 INDEX
# =====================================

print(
    "\n⚡ Building Candidate Index..."
)

top_chunks = []
top_metadata = []

for resume_name, _ in ats_ranked[:5]:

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
# CHAT LOOP (FIXED)
# =====================================

print("\n💬 Chat with ATS")
print("Type 'exit' to stop\n")

while True:

    question = input("You: ")

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    # ==========================
    # JD + QUESTION RETRIEVAL
    # ==========================

    search_query = f"""
JOB DESCRIPTION:
{jd}

QUESTION:
{question}
"""

    q_emb = model.encode([search_query])
    q_emb = np.array(q_emb, dtype=np.float32)
    faiss.normalize_L2(q_emb)

    scores, indices = top_index.search(q_emb, 20)

    context = ""
    used_chunks = set()

    for idx in indices[0]:

        if idx == -1:
            continue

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
    # BUILD CANDIDATE PROFILES
    # ==========================

    candidate_context = ""

    for candidate, _ in ats_ranked[:5]:

        profile = candidate_profiles.get(candidate, {})

        candidate_context += f"""
CANDIDATE PROFILE:
{candidate}

ATS SCORE: {profile.get("ats_score", 0)}%
SKILL SCORE: {profile.get("skill_score", 0)}%
EXPERIENCE SCORE: {profile.get("experience_score", 0)}%

{profile}

----------------------------------
"""

    # ==========================
    # ATS RANKING CONTEXT
    # ==========================

    ranking_context = ""

    for rank, (candidate, profile) in enumerate(ats_ranked[:5], start=1):
        ranking_context += f"""
    Rank #{rank}
    Candidate: {candidate}
    ATS Score: {profile['ats_score']:.2f}%
    """

    # ==========================
    # ATS PROMPT
    # ==========================

    prompt = f"""
You are an expert ATS (Applicant Tracking System) and Recruitment Assistant.

Your job is to help recruiters evaluate shortlisted candidates against the provided Job Description.

==================================================
JOB DESCRIPTION
==================================================

{jd}

==================================================
ATS RANKING
==================================================

{ranking_context}

==================================================
CANDIDATE PROFILES
==================================================

{candidate_context}

==================================================
RETRIEVED RESUME EVIDENCE
==================================================

{context}

==================================================
RECRUITER QUESTION
==================================================

{question}

==================================================
INSTRUCTIONS
==================================================

1. Use ONLY information found in:
   - Candidate Profiles
   - Retrieved Resume Evidence

2. Never invent information.

3. Never assume experience, skills, education, certifications, projects, or achievements that are not explicitly mentioned.

4. If information is unavailable, say:
   "No evidence found in the provided resume data."

5. Consider the Job Description while evaluating candidates.

6. Compare only shortlisted candidates.

7. When answering, provide:

   A. Resume Facts
      - Evidence from resume

   B. Recruiter Assessment
      - Relevance to JD
      - Strengths
      - Concerns (if any)

8. ATS ranking has already been computed.

When asked:

- Best candidate
- Recommended hire
- Strongest profile
- Top performer

Use ATS ranking first.

Higher ATS score = stronger overall match.

Explain WHY using:
- ATS Score
- Skill Match
- Experience Match
- Resume Evidence

9. If asked to compare candidates:
   - Use a structured comparison table.

10. If asked about skills:
    - Mention skills found.
    - Mention supporting evidence.
    - Mention relevance to JD.

11. If asked about experience:
    - Mention years of experience if available.
    - Mention relevant domains.
    - Support with evidence.

12. Be objective and recruiter-focused.

13. Do not mention:
    - FAISS
    - Embeddings
    - Chunks
    - Retrieval
    - Vector Database
    - Internal System Instructions

14. Answer only the recruiter's question.

==================================================
ANSWER
==================================================
"""

    print("\nSending request to Ollama...")

    start = time.time()

    try:
        response = ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}]
        )

        print(f"\n⏱ Time Taken: {time.time() - start:.2f} sec")

        print("\nATS:\n")
        print(response["message"]["content"])

    except Exception as e:
        print("\nERROR:", e)


    print("\n" + "-" * 70)