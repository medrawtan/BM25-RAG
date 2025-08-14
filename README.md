# BM25 Rerank

This project implements a Retrieval-Augmented Generation (RAG) system using BM25 algorithm combined with CrossEncoder reranking for improved information retrieval from medical guidelines.

## Features

- BM25-based document retrieval
- CrossEncoder reranking for improved relevance scoring
- Integration with Qwen API for query parsing and enhancement
- Support for Chinese and English medical documents
- FAISS integration for efficient similarity search

## Files

- `BM25_rerank.py`: Main implementation of BM25 + CrossEncoder RAG system
- `BM25_rerank_with_faiss.py`: Implementation with FAISS integration
- `BM25_rerank_addition.py`: Extended functionality
- `sentence_transformer_rag.py`: RAG implementation using Sentence Transformers
- `embedding_retrieval_comparison.py`: Comparison between different embedding methods
- `bge_m3_rag.py`: RAG implementation using BGE-M3 model
- `jiexi.py`: Parsing utilities
- `tnm.py`: TNM staging analysis

## Requirements

- Python 3.7+
- Required Python packages (see requirements.txt)

## Usage

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Set up environment variables in `.env`:
   ```
   DASHSCOPE_API_KEY=your_api_key_here
   ```

3. Run the main script:
   ```
   python BM25_rerank.py
   ```

## Note

This project uses medical data from NCCN guidelines for Non-Small Cell Lung Cancer (NSCLC). The data files are not included in this repository due to size and licensing considerations.