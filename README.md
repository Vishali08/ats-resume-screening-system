# ats-resume-screening-system
AI-powered ATS Resume Screening System using RAG, FAISS, Sentence Transformers, and Ollama for candidate retrieval, ATS scoring, re-ranking, and conversational recruiter assistance.

## Features

- PDF Resume Parsing
- Job Description Analysis
- Semantic Resume Search using FAISS
- ATS Skill & Experience Scoring
- ATS Re-Ranking
- Conversational Candidate Analysis
- Excel Export of Top Candidates
- Ollama (Llama 3.2) Integration

## Tech Stack

- Python
- Ollama
- Llama 3.2
- FAISS
- Sentence Transformers
- PDFPlumber
- Pandas
- NumPy
- LangChain Text Splitters

## Project Structure

```text
resume_screening_rag/
│
├── app.py
├── index_builder.py
├── requirements.txt
├── resumes/
├── data/
└── top_candidates.xlsx
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Ollama model:

```bash
ollama pull llama3.2
```

## Build Resume Index

Place resumes inside the `resumes/` folder and run:

```bash
python index_builder.py
```

## Run Application

```bash
python app.py
```

Paste the Job Description and type:

```text
END
```

## Workflow

1. Parse Job Description
2. Retrieve Relevant Resumes
3. Generate ATS Scores
4. Re-rank Candidates
5. Build Top-5 Candidate Index
6. Chat with ATS Assistant

Example Questions:

- Who is the best candidate?
- Compare candidate 1 and candidate 2
- Which candidate has Java experience?
- Who matches the JD best?

## ATS Scoring

```text
ATS Score =
( Skill Score × 70% ) +
( Experience Score × 30% )
```

## Future Improvements

- Streamlit UI
- Multi-role Hiring
- Recruiter Dashboard
- Interview Question Generation
- Candidate Insights

## Author

Vishali MS
