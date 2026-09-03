# Production RAG System

A production-oriented Retrieval-Augmented Generation (RAG) system built with Python, LangChain, Gemini, FAISS, BM25, BGE embeddings, HyDE, and cross-encoder reranking.

## Architecture

```text
                         User Query
                             |
             +---------------+---------------+
             |               |               |
             v               v               v
        Original Query     HyDE            BM25
             |               |               |
             v               v               |
           BGE             Gemini            |
             |               |               |
             v               v               v
           FAISS           BGE             BM25
             |               |               |
             +---------------+---------------+
                             |
                             v
                           RRF
                             |
                             v
                    Candidate Chunks
                             |
                             v
                     Cross-Encoder
                       Reranking
                             |
                             v
                      Top Child Chunks
                             |
                             v
                        Parent IDs
                             |
                             v
                     Parent Documents
                             |
                             v
                         Gemini
                             |
                             v
                   Grounded Answer
                             |
                             v
                       Page Sources '''