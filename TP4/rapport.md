# CSC8614 - Language Models

## TP4 - Retrieval-Augmented Generation (RAG)

**Student:** Mohamed Rayen Jomaa

### Exercise 1 - Starting Ollama

I chose to run Ollama on the Arcadia cluster rather than on my local computer.

#### Environment

| Component | Value |
|---|---|
| Compute node | starfighter-slurm-node-03-1 |
| GPU | NVIDIA L4 |
| GPU memory | 23034 MiB |
| NVIDIA driver | 595.84 |
| Ollama version | 0.30.4 |
| Port | 11537 |

Ollama was already installed on the cluster.

I started the server on port 11537 and checked its availability using `curl`.

![Ollama server](img/ollama_server.png)

Since Ollama and the Python scripts will run on the same compute node, I do not need an additional SSH tunnel.

#### Generation model

I selected `qwen2.5:7b` and tested it with the following prompt:

> Réponds en français : donne 3 avantages du RAG.

![Qwen generation test](img/qwen_generation.png)

The model correctly answered in French and identified three benefits of RAG: improved relevance, access to external knowledge and reduced hallucinations.

#### Embedding model    

I selected `qwen3-embedding:0.6b` for semantic retrieval.

| Model | Role | Size |
|---|---|---|
| qwen2.5:7b | Text generation | 4.7 GB |
| qwen3-embedding:0.6b | Embeddings | 639 MB |

![Installed Ollama models](img/ollama_models.png)

The `ollama ps` command also confirmed that the generation model was running entirely on the GPU, with a context length of 4096 tokens.

### Exercise 2 - Preparing the document corpus

#### Administrative documents

I selected five administrative PDFs from eCampus, covering the FISE, FISA and MSc study regulations, VAE and the internal regulations.

![Administrative PDFs](img/question_2b.png)

#### Python dependencies

I reused the Conda environment `csc8614` from the previous labs and installed the required libraries.

| Library | Version |
|---|---|
| langchain | 1.4.10 |
| langchain-core | 1.7.7 |
| langchain-community | 0.4.2 |
| langchain-ollama | 1.1.0 |
| langchain-chroma | 1.1.0 |
| langchain-text-splitters | 1.1.3 |
| chromadb | 1.5.9 |
| pypdf | 7.3.1 |
| ollama | 0.6.5 |
| tqdm | 4.70.1 |

All imports were successful, and `pip check` reported no broken requirements.

#### Email collection

I ran the provided IMAP script to retrieve emails from my university mailbox since November 11, 2026.

![IMAP download](img/question_2e_download.png)

| Data | Result |
|---|---:|
| Administrative PDFs | 5 |
| Emails found | 357 |
| Emails saved | 357 |
| Emails skipped | 0 |
| Total source files | 362 |
| SQLite cache size | 96 KB |

![Exported emails and cache](img/question_2e_emails.png)

![Anonymized email preview](img/question_2e_preview.png)

The emails were exported as Markdown files containing their metadata and textual content.

I noticed that some emails were unrelated to academic activities, such as LinkedIn notifications. This may introduce noise during retrieval.


### Exercise 3 - Building the Chroma index

The provided script loads the Markdown emails and extracts text from the PDF documents page by page. It then splits the documents into chunks, generates their embeddings and stores them in a persistent Chroma index.

#### Indexing configuration

| Parameter | Value |
|---|---|
| Embedding model | qwen3-embedding:0.6b |
| Ollama port | 11537 |
| Chunk size | 800 characters |
| Chunk overlap | 120 characters |
| Embedding batch size | 8 |

I chose a chunk size of 800 characters with an overlap of 15% to preserve some context between consecutive chunks.

I kept the original behavior of the script, which rebuilds the index if it already exists.

#### Results

| Metric | Value |
|---|---:|
| Emails loaded | 357 |
| PDF pages loaded | 102 |
| Total raw documents | 459 |
| Total chunks | 5397 |
| Embedding batches | 675 |
| Embedding time | 9 minutes |
| Persistent index size | 47 MB |

![Indexing results and smoke test](img/question_3e_indexing.png)

The number of raw documents is higher than the number of source files because each PDF page is loaded separately.

The index was successfully built and saved in `TP4/chroma_db`. I checked its existence and size using `ls` and `du`.

A deprecation warning appeared during PDF loading, but it did not prevent the indexing process from completing.

### Exercise 4 - Testing the retrieval

I used the same embedding model as in Exercise 3 and set `TOP_K` to 5.

| Parameter | Value |
|---|---|
| Embedding model | qwen3-embedding:0.6b |
| Top-k | 5 |
| Port | 11537 |

#### Query 1 - PFE topics

> Quels sont les sujets de PFE proposés ?

![PFE retrieval](img/question_4e_pfe.png)

None of the five displayed excerpts clearly mentions a proposed PFE topic. Most of the retrieved documents are unrelated emails or general information about academic activities.

This may be due to missing information in the corpus or poor retrieval quality.

#### Query 2 - UE validation

> Comment valider une UE ?

![UE retrieval](img/question_4e_ue.png)

The first result is directly related to UE validation in the FISE study regulations.

All five results are administrative PDFs, which is the expected document type. However, several chunks come from the same document, and some results concern FISA rather than FISE.

#### Query 3 - Language Models exam

> What is the date of the exam of the Language Models course?

![Exam retrieval](img/question_4e_exam.png)

The first result is an email about the CSC8614 final exam and lab report deadline. This is the expected source, although the exact exam date is not visible in the displayed excerpt.

The remaining results are less relevant.

#### Overall observations

| Query | Relevant source at rank 1 | Observation |
|---|---|---|
| PFE topics | No | No clear evidence in the displayed excerpts |
| UE validation | Yes | Relevant but partially redundant results |
| Exam date | Yes | Correct source followed by unrelated results |

The retrieval quality varies depending on the question. I kept the initial configuration for the next exercise to check how the LLM handles both relevant and insufficient context.

### Exercise 5 - Complete RAG pipeline

I used the following configuration:

| Parameter | Value |
|---|---|
| Generation model | qwen2.5:7b |
| Embedding model | qwen3-embedding:0.6b |
| Top-k | 5 |
| Port | 11537 |

I kept the original prompt provided in the script.

#### PFE topics

![PFE answer](img/question_5e_pfe.png)

The model returned "Insufficient information" instead of inventing PFE topics. This is consistent with the retrieval results from Exercise 4. However, the cited document does not appear relevant to the question.

#### UE validation

![UE validation answer](img/question_5e_ue.png)

The model answered that the final UE grade must be at least 10/20 and that no ECUE grade can be below 7/20.

I checked Section 9.3 of the FISE study regulations and confirmed both conditions. However, the additional citation of the FISA regulations was unnecessary.

I also noticed that the model answered in English even though the question was in French.

#### Language Models exam

![Exam date answer](img/question_5e_exam.png)

The model returned Friday, February 5th at 9:00 AM as the exam date and cited the relevant email from the professor.

I checked the original email and confirmed that both the date and time were correct.
#### Robustness test

![Robustness test](img/question_5e_robustness.png)

For the weather question, the model correctly returned "Insufficient information" without inventing a forecast.

However, it cited all five retrieved documents even though they were unrelated to the weather.

Overall, the model can abstain when the available context is insufficient, but the relevance of its citations still needs improvement.

### Exercise 6 - Evaluation

#### Evaluation dataset

I created a dataset of 12 questions, with six questions related to emails and six related to administrative PDFs.

Each question has an ID, a question text and an expected document type.

![Evaluation dataset](img/question_6h_dataset.png)

#### Quantitative evaluation

I ran the provided evaluation script with `TOP_K = 5` and the same embedding model used during indexing.

![Evaluation results - Part 1](img/question_6h_recall_part1.png)

![Evaluation results - Part 2](img/question_6h_recall_part2.png)

| Metric | Result |
|---|---:|
| Number of questions | 12 |
| Email hits | 6/6 |
| Administrative PDF hits | 6/6 |
| Total hits | 12/12 |
| Proxy Recall@5 | 100% |

All questions retrieved at least one chunk of the expected document type.

However, this metric only checks the document type, not the relevance of the retrieved content.

For example, the PFE question was counted as a hit because emails were retrieved, even though none of the displayed excerpts provided a PFE topic.

Therefore, a Proxy Recall@5 of 100% does not mean that all questions can be answered correctly.

#### Qualitative evaluation

| Question | Score | Explanation |
|---|---:|---|
| PFE topics | 1/2 | Appropriate abstention, but the citation was not relevant. |
| UE validation | 2/2 | Both conditions were confirmed in Section 9.3 of the FISE study regulations. |
| Language Models exam | 2/2 | The date and time were confirmed in the original email. |
| Total | 5/6 | |

![Example of a generated answer](img/question_5e_exam.png)

I manually checked the two factual answers against their original sources. Both were correct.

#### Error analysis

**Failure 1 - PFE topics**

The retrieved chunks did not clearly contain any PFE proposals. Some of them came from unrelated emails, such as LinkedIn notifications.

The problem may come from irrelevant documents in the corpus or missing information.

A possible improvement would be to filter unrelated emails before indexing and check whether the corpus actually contains PFE proposals.

**Failure 2 - Irrelevant citations during abstention**

For the weather question, the model correctly returned "Insufficient information". However, it cited all five retrieved documents even though none provided weather information.

This shows that the model can follow the abstention rule while still producing irrelevant citations.

A possible improvement would be to explicitly instruct the model not to cite documents when abstaining due to insufficient evidence.
### Conclusion

I built a local RAG pipeline using Ollama, LangChain and Chroma.
The system successfully indexed 5397 chunks and retrieved the expected document type for all 12 evaluation questions.
It also demonstrated the ability to abstain when the available context was insufficient.
However, the PFE example showed that retrieving the correct document type does not guarantee relevant evidence.
I also observed some weak citations and ambiguity between different regulations.
My priority improvement would be to filter documents using more specific metadata before generating an answer.