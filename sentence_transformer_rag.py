#!/usr/bin/env python3
"""
RAG Test using SentenceTransformer for embedding-based retrieval
"""

import json 
import torch
import numpy as np
from pathlib import Path

# --- 导入 ---
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import jieba
from dotenv import load_dotenv
import os
from openai import OpenAI

# ----------------
load_dotenv()

# --- 全局变量 ---
DATA_FILE_PATH = Path(__file__).parent / "Non-SmallCellLungCancer_2025.V5_EN.json"
OUTPUT_DIR = Path(__file__).parent / "rag_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# --- SentenceTransformer向量检索器 ---
class SentenceTransformerRetriever:
    """
    基于SentenceTransformer的向量检索器
    """
    def __init__(self, embedding_model_name='sentence-transformers/all-MiniLM-L6-v2'):
        """
        初始化SentenceTransformer检索器
        """
        # 加载SentenceTransformer模型用于生成嵌入向量
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.index = None
        self.documents = []
        self.metadata = []
        
    def encode_texts(self, texts):
        """
        对文本进行编码生成向量表示
        """
        embeddings = self.embedding_model.encode(texts)
        return embeddings.astype('float32')
        
    def build_index(self, documents, metadata=None):
        """
        构建向量索引
        """
        self.documents = documents
        self.metadata = metadata if metadata else [{}] * len(documents)
        
        # 对所有文档进行编码
        doc_embeddings = self.encode_texts(documents)
        
        # 创建Faiss索引
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
        
        # 归一化向量以提高检索效果
        faiss.normalize_L2(doc_embeddings)
        
        # 添加到索引
        self.index.add(doc_embeddings)
        print(f"✅ 向量索引构建完成，包含 {len(documents)} 个文档")
        
    def search(self, query, top_k=10):
        """
        使用向量相似度搜索相似文档
        """
        if self.index is None:
            raise ValueError("索引未构建，请先调用build_index方法")
            
        # 对查询进行编码
        query_embedding = self.encode_texts([query])
        faiss.normalize_L2(query_embedding)
        
        # 执行搜索
        scores, indices = self.index.search(query_embedding, top_k)
        
        # 返回结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # Faiss返回-1表示没有找到更多结果
                results.append((self.documents[idx], float(score), int(idx)))
                
        return results


def load_guideline_pages():
    """Load page_summary_text from the JSON file"""
    data_file = Path(DATA_FILE_PATH)
    if not data_file.exists():
        print(f"❌ Data file not found at {data_file}")
        return [], []
    try:
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        pages_data = data.get("nccn_guidelines", [])[0].get("pages", [])
        documents = []  # 存储 page_summary_text
        metadata = []  # 存储 page_number, page_title 等元信息
        for page in pages_data:
            summary = page.get("page_summary_text", "").strip()
            if summary:
                documents.append(summary)
                # 保存元信息用于展示
                metadata.append(
                    {
                        "page_number": page.get("page_number", "N/A"),
                        "page_title": page.get("page_title", "N/A"),
                        "rule_category": page.get("rule_category", "N/A"),
                        "full_content": page.get("page_content", ""),
                    }
                )
        print(f"✅ Loaded {len(documents)} page summaries from guideline data")
        return documents, metadata
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return [], []


def rerank_documents_with_cross_encoder(
    model, query: str, search_results: list, top_k: int = None
) -> list:
    """
    使用 CrossEncoder 对检索出的文档进行重排序。
    Args:
        model: 已加载的 CrossEncoder 模型实例。
        query: 用户查询。
        search_results: 检索结果 [(doc_text, similarity_score, original_index), ...]
        top_k: 返回前 k 个文档。
    Returns:
        list: [(doc_text, ce_score, similarity_score, original_index), ...] 按 ce_score 降序排列
    """
    if not search_results:
        return []
    # 提取检索出的文档文本
    documents_to_rerank = [res[0] for res in search_results]
    try:
        # 使用CrossEncoder进行重排序
        reranked_results = model.rank(
            query, documents_to_rerank, return_documents=True, top_k=top_k
        )
        # 映射回原始信息
        final_results = []
        for res in reranked_results:
            original_index = search_results[res["corpus_id"]][2]
            similarity_score = search_results[res["corpus_id"]][1]
            final_results.append(
                (res["text"], res["score"], similarity_score, original_index)
            )
        return final_results
    except Exception as e:
        print(f"❌ Error during CrossEncoder reranking: {e}")
        # Fallback: 返回原始检索结果
        fallback_results = [
            (doc, similarity_score, similarity_score, idx) for doc, similarity_score, idx in search_results
        ]
        fallback_results.sort(key=lambda x: x[1], reverse=True)
        return fallback_results[:top_k] if top_k else fallback_results


# --- 主测试函数 ---
def test_sentence_transformer_rag():
    """Test the RAG pipeline with SentenceTransformer-based retrieval"""
    print("=" * 80)
    print("RAG TEST: SentenceTransformer-based Retrieval + CrossEncoder Reranker")
    print("=" * 80)
    try:
        # 1. 加载数据
        print("1. Loading guideline data...")
        documents, metadata = load_guideline_pages()
        if not documents:
            print("❌ No documents loaded. Exiting.")
            return
        print(f"   -> Loaded {len(documents)} documents.")

        # 2. 初始化 SentenceTransformer 检索器
        print("\n2. Loading SentenceTransformer retriever...")
        st_retriever = SentenceTransformerRetriever('sentence-transformers/all-MiniLM-L6-v2')
        st_retriever.build_index(documents, metadata)
        print("   ✅ SentenceTransformer retriever loaded.")

        # 3. 初始化 CrossEncoder 模型
        print("\n3. Loading CrossEncoder model: BAAI/bge-reranker-v2-m3...")
        cross_encoder_model = CrossEncoder("BAAI/bge-reranker-v2-m3")
        print("   ✅ CrossEncoder model loaded.")

        # --- 测试查询 ---
        test_query = "肺癌患者治疗方案"
        print(f"\n4. Testing query: {test_query}")
        
        # --- 向量检索 ---
        print("\n--- 向量检索 ---")
        vector_results = st_retriever.search(test_query, top_k=20)
        print(f"   检索到 {len(vector_results)} 个文档")
        
        # --- CrossEncoder 重排序 ---
        print("\n--- CrossEncoder 重排序 ---")
        reranked_results = rerank_documents_with_cross_encoder(
            cross_encoder_model,
            test_query,
            vector_results,
            top_k=10,
        )
        print(f"   重排序后保留 {len(reranked_results)} 个文档")
        
        # --- 结果展示 ---
        print("\n--- Top 5 Results ---")
        for i, (doc, ce_score, similarity_score, original_index) in enumerate(reranked_results[:5]):
            meta = metadata[original_index]
            print(f"{i+1}. CE Score: {ce_score:.4f}, Similarity Score: {similarity_score:.4f}")
            print(f"   Page: {meta['page_number']} - {meta['page_title']}")
            print(f"   Content: {doc[:100]}...")
            print()

    except Exception as e:
        print(f"❌ Fatal error during test: {e}")
        import traceback
        traceback.print_exc()


# --- 主入口 ---
if __name__ == "__main__":
    test_sentence_transformer_rag()