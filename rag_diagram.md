# Insurellm RAG Diagram

<div style="display:flex; gap:20px; align-items:flex-start;">
  <div style="flex:2; min-width:0;">

```mermaid
flowchart TD
    A[User asks question] --> B[main_new.py]
    B --> C[Load Markdown files from knowledge-base]
    C --> D[DirectoryLoader + TextLoader]
    D --> E[Documents with metadata]
    E --> F[RecursiveCharacterTextSplitter]
    F --> G[Text chunks]
    G --> H[HuggingFaceEmbeddings]
    H --> I[(Chroma Vector DB)]
    I --> J[Retriever]
    J --> K[Relevant chunks for the question]
    K --> L[System Prompt + Context]
    L --> M[Qwen/Qwen2.5-7B-Instruct]
    M --> N[Final answer]
    N --> O[Display response]
