# Turf Booking Knowledge Assistant - Enhancement Requirement

## 1. Business Problem

The current Turf Booking Knowledge Assistant allows users to upload a Turf Booking Rules PDF and ask questions in natural language instead of manually searching through the document.

However, the current implementation retrieves only one document chunk (k=1). If the retrieved chunk is not closely related to the user's query, the application returns a low confidence score and the generated answer may not be accurate.

The objective of this enhancement is to improve the retrieval process, increase answer accuracy, improve the confidence score, and make the application production-ready.

---

## 2. Current Implementation

The current application performs the following steps:

1. Upload one or more PDF documents.
2. Extract text from the PDF.
3. Split the text into chunks.
4. Generate embeddings using Hugging Face.
5. Store embeddings in ChromaDB.
6. Retrieve only one relevant chunk (k=1).
7. Display the retrieved answer along with the confidence score.

Current Architecture:

User Question
        ↓
Embedding Model
        ↓
ChromaDB
        ↓
Retriever (k=1)
        ↓
Single Retrieved Chunk
        ↓
Answer + Confidence Score

---

## 3. Current Limitations

- Only one document chunk is retrieved.
- Retrieved chunk may not be the best match.
- Confidence score is often low.
- Answer quality depends on a single retrieved chunk.
- No Open Source LLM is used to generate better contextual answers.
- Confidence score calculation is not clearly understood.

---

## 4. Enhancement Requirements

The following improvements need to be implemented.

### 4.1 Improve Chunking Strategy

- Study different chunking strategies.
- Improve chunk size and chunk overlap if required.
- Select a production-ready chunking strategy.

---

### 4.2 Increase Retrieval Value (k)

Current:

k = 1

Required:

k = 3

Reason:

Instead of retrieving only one chunk, retrieve the top three most relevant chunks.

This allows the LLM to choose the most appropriate context while generating the answer.

---

### 4.3 Add an Open Source LLM

Integrate an Open Source LLM after document retrieval.

Possible models:

- Llama 3
- Mistral
- Gemma
- Qwen

The LLM should generate the final answer using the retrieved document chunks.

---

### 4.4 Improve Confidence Score

Need to understand:

- How the confidence score is calculated.
- Where the confidence score is coming from.
- Where it is stored in the application.
- Why the confidence score is low.
- How retrieval affects confidence score.
- How confidence score can be improved.

---

### 4.5 Production-Level Improvements

Understand and implement production best practices such as:

- Better chunking
- Better retrieval
- Open Source LLM integration
- Improved response quality
- Higher confidence score
- Better user experience

---

## 5. Expected Workflow

User Question
        ↓
Embedding Model
        ↓
ChromaDB
        ↓
Retriever (k=3)
        ↓
Top 3 Relevant Chunks
        ↓
Open Source LLM
        ↓
Final Answer
        ↓
Confidence Score

---

## 6. Expected Outcome

After implementing the enhancements, the application should:

- Retrieve more relevant document chunks.
- Improve answer accuracy.
- Improve confidence score.
- Generate better contextual answers using an Open Source LLM.
- Follow production-ready RAG architecture.
- Clearly explain how the confidence score is calculated and displayed.

---

## 7. Questions to Investigate

- Which chunking strategy is best?
- Why should k be increased from 1 to 3?
- Which Open Source LLM is most suitable?
- How is the confidence score calculated?
- Where is the confidence score stored?
- How can the confidence score be improved?