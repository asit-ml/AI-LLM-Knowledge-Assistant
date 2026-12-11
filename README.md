# AI & LLM Knowledge Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) assistant built with Langflow. It answers questions about Artificial Intelligence, Machine Learning, Large Language Models, prompt engineering, embeddings and RAG using a five-document knowledge base.

## What I built

The workflow reads five text documents and ingests their content into a Langflow Knowledge Base. At question time, it retrieves relevant content, formats the retrieved material with the user's question, and sends both to a Gemini model to generate a beginner-friendly response. The prompt instructs the assistant to acknowledge when the supplied knowledge base does not contain enough information instead of inventing an answer.

## Architecture

**Knowledge ingestion:** `Read File -> Knowledge (Ingest)`

**Question answering:** `Chat Input -> Knowledge (Retrieve) -> Parser -> Prompt -> Agent -> Chat Output`

The original question is also connected directly to the Prompt's `question` variable. Retrieved text is connected to the Prompt's `context` variable.

## Technology and configuration

- Workflow builder: Langflow 1.13.1 (version recorded in the exported workflow)
- LLM provider: Google Generative AI
- Language model selected in the workflow: `gemini-3.5-flash-lite`
- Embedding provider: Google Generative AI
- Embedding model used for the knowledge base: `models/gemini-embedding-001`
- Vector storage: SQLite Local
- Knowledge Base referenced by the workflow: `AI_LLM_Basics_KB_v2`
- Ingest chunk size: 1,000 characters
- Retrieval Top K: 5

The Google API key is not included in this repository. Configure your own credential inside Langflow.

## Knowledge-base documents

| File | Contents |
|---|---|
| `knowledge/01_ai_ml_dl_basics.txt` | AI, ML, Deep Learning, learning settings and examples |
| `knowledge/02_llm_fundamentals.txt` | LLMs, tokens, Transformers, attention, context windows, training and inference |
| `knowledge/03_prompt_engineering.txt` | Prompt structure, zero-shot and few-shot prompting, prompt-injection awareness |
| `knowledge/04_embeddings_and_rag.txt` | Embeddings, vector stores, RAG workflow, chunking, RAG versus fine-tuning |
| `knowledge/05_llm_limitations_and_evaluation.txt` | Hallucinations, bias, privacy, evaluation and human review |

## Repository structure

```text
AI-LLM-Knowledge-Assistant/
├── README.md
├── app.py
├── requirements.txt
├── .gitignore
├── knowledge/
│   ├── 01_ai_ml_dl_basics.txt
│   ├── 02_llm_fundamentals.txt
│   ├── 03_prompt_engineering.txt
│   ├── 04_embeddings_and_rag.txt
│   └── 05_llm_limitations_and_evaluation.txt
├── langflow/
│   └── workflow.json
└── screenshots/
    ├── 01_full_langflow_workflow.png
    ├── 02_custom_prompt_template.png
    └── 03_playground_test_evidence.png
```

## How to import and run

**Important:** The exported `workflow.json` does not package the local SQLite Knowledge Base or the files uploaded to the Read File component. The text files are included in this repository, but the Knowledge Base must be recreated and populated in the local Langflow installation.

1. Open Langflow Desktop.
2. Configure Google Generative AI credentials with your own Google AI Studio API key. Never commit or share the key.
3. Create a Knowledge Base named exactly `AI_LLM_Basics_KB_v2`.
4. Choose `models/gemini-embedding-001` as the embedding model and `SQLite Local` as the DB provider.
5. Import `langflow/workflow.json` into Langflow.
6. Confirm both Knowledge components reference `AI_LLM_Basics_KB_v2`.
7. In the Ingest branch, upload the five files from `knowledge/` using Read File, then run Read File and Knowledge (Ingest).
8. Confirm the other Knowledge component is in Retrieve mode and uses the same Knowledge Base.
9. Open Playground and test the example questions below.

If the current Langflow version presents different import or provider options, use the equivalent options in that version and update these steps to match what you verify.

## Implementation screenshots

The screenshots below were captured from the working Langflow project during development.

### Full workflow

![Full Langflow workflow](screenshots/01_full_langflow_workflow.png)

The canvas shows the document-ingestion branch and the question-answering branch, including Chat Input, Knowledge Retrieve, Parser, Prompt, Agent and Chat Output.

### Prompt template

![Custom prompt template](screenshots/02_custom_prompt_template.png)

The prompt combines retrieved context with the user's question and instructs the assistant to use simple language and avoid unsupported answers.

### Playground test evidence

![Playground test evidence](screenshots/03_playground_test_evidence.png)

This capture shows the RAG-versus-fine-tuning response and examples where the assistant declines to answer questions not covered by the knowledge base.

## Example questions and test results

These tests were run in the Langflow Playground during development.

| Test | Question | Observed result | Status |
|---|---|---|---|
| 1 | What is the difference between Artificial Intelligence, Machine Learning and Deep Learning? | Explained the hierarchy, definitions and examples. | Pass |
| 2 | What is Retrieval-Augmented Generation (RAG)? Explain how it works step by step and why it is useful compared to asking an LLM directly. | Explained the RAG workflow, retrieval and the role of external context. | Pass |
| 3 | What is the difference between RAG and fine-tuning? | Distinguished retrieval at answer time from updating model parameters. | Pass |
| 4 | What is the capital of France? | Stated that the answer was not available in the current knowledge base. | Pass |

### Retrieval-grounding check

For the RAG-versus-fine-tuning question, the Knowledge Retrieve component returned five chunks. The most relevant chunk came from `04_embeddings_and_rag.txt` and contained the definitions of RAG and fine-tuning. Other chunks came from the prompt-engineering, LLM-fundamentals, AI/ML/DL, and limitations documents. The final response reflected the main retrieved definitions.

This is a functional grounding check for the tested query, not a comprehensive retrieval benchmark. The current Top K setting is 5, so less relevant chunks can also be returned.

## What I learned

- How RAG separates document ingestion from question-time retrieval.
- How embedding models convert text into vectors for semantic search.
- How vector storage supports similarity-based retrieval.
- How a prompt combines retrieved context with a user's question before sending it to an LLM.
- Why an assistant should acknowledge when its knowledge base does not contain enough information.
- Why retrieval quality and answer quality both need to be evaluated.

## Challenges faced and how I addressed them

**Embedding output mismatch:** The first embedding choice caused an ingestion error because the provider returned an unexpected number of vectors. I switched to `models/gemini-embedding-001`, recreated the Knowledge Base, and confirmed that five chunks were created with zero skipped rows.

**LLM quota limitation:** The initially selected Gemini model returned a 429 quota error with a free-tier limit of zero. I switched the Agent to `gemini-3.5-flash-lite`, which worked with the configured provider.

**Workflow output inspection:** The Knowledge component's output menu was initially confusing. I used the component output inspector after building the component to inspect the retrieved chunks.

## Limitations and possible improvements

- The knowledge base is intentionally small and introductory.
- The current retriever returns up to five chunks; precision could be improved by evaluating different Top K values and chunking settings.
- The out-of-scope test checks one example only. More paraphrased, ambiguous, unrelated and prompt-injection tests should be added.
- The knowledge base uses local SQLite storage and must be recreated when the workflow is imported into another Langflow installation.
- Future improvements could include a larger knowledge base, citations to source documents, a broader evaluation set, conversation memory and a simple web interface.

## Security

- Do not commit Google API keys, credentials, tokens or local database files.
- Configure credentials inside Langflow on the machine where the workflow is run.
- The exported workflow's Agent API-key field was empty when inspected. The export did not contain a Google API key.

-----

## Streamlit Web Demo

This project includes a browser-based chat interface built using Streamlit.

It uses the five knowledge documents and Gemini models to answer questions about AI, ML, LLMs and RAG.

The Streamlit application is a companion RAG implementation. The original Langflow workflow is available in `langflow/workflow.json`.

### Run locally

1. Install dependencies:
   `pip install -r requirements.txt`

2. Configure your `GEMINI_API_KEY`.

3. Start the application:
   `streamlit run app.py`

### Deployment

The application can be deployed using Streamlit Community Cloud. Add your Gemini API key under the application's Secrets settings.

Never upload API keys to GitHub.
