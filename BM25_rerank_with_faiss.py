#!/usr/bin/env python3
"""
RAG Test for NCCN NSCLC Guidelines using BM25 + CrossEncoder Reranker + Faiss
集成Qwen API进行查询解析和增强
"""

import json 
import torch
import numpy as np
from pathlib import Path
import faiss  # 添加faiss导入

# --- 导入 ---
from sentence_transformers import CrossEncoder, SentenceTransformer
from rank_bm25 import BM25Okapi
import jieba  # 用于中文分词，如果处理英文可以去掉或用其他方法
from dotenv import load_dotenv  # 添加这行
import os  # 添加这行
from openai import OpenAI

# ----------------
load_dotenv()  # 加载 .env 文件中的环境变量
# --- Qwen API 配置 ---
# --- 全局变量 ---
# 假设 JSON 文件在当前脚本同目录下
DATA_FILE_PATH = Path(__file__).parent / "Non-SmallCellLungCancer_2025.V5_EN.json"
# 如果文件在别处，请修改为绝对路径，例如：
# DATA_FILE_PATH = Path("/path/to/your/Non-SmallCellLungCancer_2025.V5_EN.txt")

# --- 输出文件配置 ---
OUTPUT_DIR = Path(__file__).parent / "rag_output"
OUTPUT_DIR.mkdir(exist_ok=True)  # 创建输出目录

# --- Qwen API 配置 ---
# 从环境变量读取API密钥
api_key = os.getenv("DASHSCOPE_API_KEY")
if not api_key:
    raise ValueError("请在 .env 文件中设置 DASHSCOPE_API_KEY")

client = OpenAI(
    api_key=api_key,  # 从环境变量读取
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


# --- Faiss向量检索模块 ---
class FaissRetriever:
    """
    基于Faiss的向量检索器
    """
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        """
        初始化Faiss检索器
        """
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.metadata = []
        
    def encode_documents(self, documents):
        """
        对文档进行编码
        """
        embeddings = self.model.encode(documents)
        return embeddings.astype('float32')
        
    def build_index(self, documents, metadata=None):
        """
        构建Faiss索引
        """
        self.documents = documents
        self.metadata = metadata if metadata else [{}] * len(documents)
        
        # 编码文档
        embeddings = self.encode_documents(documents)
        
        # 创建Faiss索引
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
        
        # 归一化向量
        faiss.normalize_L2(embeddings)
        
        # 添加到索引
        self.index.add(embeddings)
        print(f"✅ Faiss index built with {len(documents)} documents")
        
    def search(self, query, top_k=10):
        """
        搜索相似文档
        """
        if self.index is None:
            raise ValueError("索引未构建，请先调用build_index方法")
            
        # 编码查询
        query_embedding = self.model.encode([query]).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # 搜索
        scores, indices = self.index.search(query_embedding, top_k)
        
        # 返回结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # Faiss返回-1表示没有找到更多结果
                results.append((self.documents[idx], float(score), int(idx)))
                
        return results


# --- 原有函数保持不变 ---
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
        metadata = []  # 存储 page_number, page_title 等元信息，用于结果展示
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
                        "full_content": page.get("page_content", ""),  # 添加完整内容
                    }
                )
        print(f"✅ Loaded {len(documents)} page summaries from guideline data")
        return documents, metadata
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return [], []


def tokenize(text):
    """Simple tokenizer. Can be improved based on language."""
    return list(jieba.cut_for_search(text.lower()))


def create_bm25_index(documents):
    """Create a BM25 index from the list of documents."""
    print("Creating BM25 index...")
    tokenized_corpus = [tokenize(doc, ) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    print("✅ BM25 index created")
    return bm25, tokenized_corpus


def bm25_search(bm25_index, query, documents, top_k=20):
    """
    Search using BM25 and return top_k documents with scores.
    Returns: list of (doc_index, score)
    """
    tokenized_query = tokenize(query)
    doc_scores = bm25_index.get_scores(tokenized_query)
    # Get top_k indices sorted by score (descending)
    top_indices = sorted(
        range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True
    )[:top_k]
    # Prepare results as (document, score) tuples for reranker
    # Also keep indices for mapping back to metadata if needed
    results = [
        (documents[i], doc_scores[i], i) for i in top_indices if doc_scores[i] > 0
    ]
    return results


def rerank_documents_with_cross_encoder(
    model, query: str, bm25_results: list, top_k: int = None
) -> list:
    """
    使用 CrossEncoder 对 BM25 检索出的文档进行重排序。
    Args:
        model: 已加载的 CrossEncoder 模型实例。
        query: 用户查询。
        bm25_results: BM25 返回的结果列表 [(doc_text, bm25_score, original_index), ...]
        top_k: 返回前 k 个文档。如果为 None，则返回所有输入文档的结果。
    Returns:
        list: [(doc_text, ce_score, bm25_score, original_index), ...] 按 ce_score 降序排列
    """
    if not bm25_results:
        return []
    # 提取 BM25 检索出的文档文本
    documents_to_rerank = [res[0] for res in bm25_results]
    try:
        # sentence-transformers 的 rank 方法可以直接处理
        # return_documents=True 会将原始文档文本也包含在结果中
        # top_k 控制返回的数量
        reranked_results = model.rank(
            query, documents_to_rerank, return_documents=True, top_k=top_k
        )
        # 结果格式: [{'corpus_id': 2, 'score': 0.987, 'text': '...'}, ...]
        # corpus_id 是 documents_to_rerank 列表中的索引
        # 我们需要将其映射回原始 bm25_results 的信息
        final_results = []
        for res in reranked_results:
            original_index = bm25_results[res["corpus_id"]][
                2
            ]  # 从 bm25_results 获取原始索引
            bm25_score = bm25_results[res["corpus_id"]][
                1
            ]  # 从 bm25_results 获取 BM25 分数
            final_results.append(
                (res["text"], res["score"], bm25_score, original_index)
            )
        # 按照 CrossEncoder 分数降序排列 (rank 方法已经做了)
        # final_results.sort(key=lambda x: x[1], reverse=True)
        return final_results
    except Exception as e:
        print(f"❌ Error during CrossEncoder reranking: {e}")
        # Fallback: 返回原始 BM25 结果，CE 分数设为 BM25 分数或默认值
        fallback_results = [
            (doc, bm25_score, bm25_score, idx) for doc, bm25_score, idx in bm25_results
        ]
        fallback_results.sort(key=lambda x: x[1], reverse=True)  # 按 BM25 分数排序
        return fallback_results[:top_k] if top_k else fallback_results


# --- 主测试函数 - 集成Qwen API和Faiss ---
def test_rag_pipeline_with_faiss():
    """Test the full RAG pipeline with Faiss"""
    print("=" * 80)
    print("RAG TEST: NCCN NSCLC Guidelines (BM25 + Faiss + CrossEncoder Reranker)")
    print("=" * 80)
    try:
        # 1. 加载数据
        print("1. Loading guideline data...")
        documents, metadata = load_guideline_pages()
        if not documents:
            print("❌ No documents loaded. Exiting.")
            return
        print(f"   -> Loaded {len(documents)} documents.")

        # 2. 初始化 Faiss 检索器
        print("\n2. Loading Faiss retriever...")
        faiss_retriever = FaissRetriever('sentence-transformers/all-MiniLM-L6-v2')
        faiss_retriever.build_index(documents, metadata)
        print("   ✅ Faiss retriever loaded.")

        # 3. 初始化 CrossEncoder 模型
        print("\n3. Loading CrossEncoder model: BAAI/bge-reranker-v2-m3...")
        cross_encoder_model = CrossEncoder("BAAI/bge-reranker-v2-m3")
        print("   ✅ CrossEncoder model loaded.")

        # 4. 创建 BM25 索引
        print("\n4. Creating BM25 index...")
        bm25_index, _ = create_bm25_index(documents)

        # --- 测试查询 ---
        test_query = "肺癌患者治疗方案"
        print(f"\n5. Testing query: {test_query}")
        
        # --- BM25 检索 ---
        print("\n--- BM25 Retrieval ---")
        bm25_results = bm25_search(bm25_index, test_query, documents, top_k=20)
        print(f"   Found {len(bm25_results)} documents with BM25")
        
        # --- Faiss 检索 ---
        print("\n--- Faiss Retrieval ---")
        faiss_results = faiss_retriever.search(test_query, top_k=20)
        print(f"   Found {len(faiss_results)} documents with Faiss")
        
        # --- CrossEncoder 重排序 (基于BM25结果) ---
        print("\n--- CrossEncoder Reranking (based on BM25 results) ---")
        reranked_results = rerank_documents_with_cross_encoder(
            cross_encoder_model,
            test_query,
            bm25_results,
            top_k=10,
        )
        print(f"   Reranked {len(reranked_results)} documents")
        
        # --- 结果展示 ---
        print("\n--- Top 5 Results ---")
        for i, (doc, ce_score, bm25_score, original_index) in enumerate(reranked_results[:5]):
            meta = metadata[original_index]
            print(f"{i+1}. CE Score: {ce_score:.4f}, BM25 Score: {bm25_score:.4f}")
            print(f"   Page: {meta['page_number']} - {meta['page_title']}")
            print(f"   Content: {doc[:100]}...")
            print()

    except Exception as e:
        print(f"❌ Fatal error during test: {e}")
        import traceback
        traceback.print_exc()


# --- 测试查询 ---
test_queries = [
    "肺癌患者治疗方案"
]

# --- 主入口 ---
if __name__ == "__main__":
    test_rag_pipeline_with_faiss()