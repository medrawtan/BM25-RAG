#!/usr/bin/env python3
"""
比较不同嵌入模型在检索任务中的表现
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

# ----------------
load_dotenv()

# --- 全局变量 ---
DATA_FILE_PATH = Path(__file__).parent / "Non-SmallCellLungCancer_2025.V5_EN.json"
OUTPUT_DIR = Path(__file__).parent / "rag_output"
OUTPUT_DIR.mkdir(exist_ok=True)


class EmbeddingRetriever:
    """
    通用的嵌入向量检索器
    """
    def __init__(self, model_name):
        """
        初始化检索器
        """
        self.model_name = model_name
        self.embedding_model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.metadata = []
        
    def encode_texts(self, texts):
        """
        对文本进行编码生成向量表示
        """
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        return embeddings.astype('float32')
        
    def build_index(self, documents, metadata=None):
        """
        构建向量索引
        """
        self.documents = documents
        self.metadata = metadata if metadata else [{}] * len(documents)
        
        # 对所有文档进行编码
        print(f"Encoding {len(documents)} documents with {self.model_name}...")
        doc_embeddings = self.encode_texts(documents)
        
        # 创建Faiss索引
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
        
        # 归一化向量以提高检索效果
        faiss.normalize_L2(doc_embeddings)
        
        # 添加到索引
        self.index.add(doc_embeddings)
        print(f"✅ 向量索引构建完成 ({self.model_name})，包含 {len(documents)} 个文档")
        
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


def compare_embedding_models():
    """比较不同嵌入模型的检索效果"""
    print("=" * 80)
    print("比较不同嵌入模型的检索效果")
    print("=" * 80)
    
    # 1. 加载数据
    print("1. 加载数据...")
    documents, metadata = load_guideline_pages()
    if not documents:
        print("❌ 没有加载到文档，退出。")
        return
    print(f"   -> 加载了 {len(documents)} 个文档")

    # 2. 定义要测试的嵌入模型
    models_to_test = [
        'sentence-transformers/all-MiniLM-L6-v2',  # 轻量级英文模型
        'sentence-transformers/all-mpnet-base-v2', # 更强大的英文模型
    ]
    
    # 3. 测试查询
    test_queries = [
        "肺癌患者治疗方案",
        "非小细胞肺癌的诊断标准",
        "化疗药物的副作用管理"
    ]
    
    # 4. 对每个模型进行测试
    for model_name in models_to_test:
        print(f"\n{'='*50}")
        print(f"测试模型: {model_name}")
        print(f"{'='*50}")
        
        try:
            # 初始化检索器
            retriever = EmbeddingRetriever(model_name)
            retriever.build_index(documents, metadata)
            
            # 对每个查询进行测试
            for i, query in enumerate(test_queries, 1):
                print(f"\n--- 查询 {i}: {query} ---")
                
                # 执行检索
                results = retriever.search(query, top_k=5)
                
                # 显示结果
                for j, (doc, score, idx) in enumerate(results):
                    meta = metadata[idx]
                    print(f"  {j+1}. 相似度: {score:.4f}")
                    print(f"     页面: {meta['page_number']} - {meta['page_title']}")
                    print(f"     内容: {doc[:80]}...")
                    
        except Exception as e:
            print(f"❌ 测试模型 {model_name} 时出错: {e}")
            continue


def hybrid_retrieval_example():
    """
    混合检索示例：结合向量检索和重排序
    """
    print("\n" + "=" * 80)
    print("混合检索示例：向量检索 + CrossEncoder重排序")
    print("=" * 80)
    
    # 1. 加载数据
    documents, metadata = load_guideline_pages()
    if not documents:
        print("❌ 没有加载到文档，退出。")
        return
        
    # 2. 初始化向量检索器
    print("初始化向量检索器...")
    retriever = EmbeddingRetriever('sentence-transformers/all-MiniLM-L6-v2')
    retriever.build_index(documents, metadata)
    
    # 3. 初始化重排序模型
    print("加载CrossEncoder重排序模型...")
    cross_encoder = CrossEncoder("BAAI/bge-reranker-v2-m3")
    
    # 4. 测试查询
    query = "肺癌患者治疗方案"
    print(f"\n测试查询: {query}")
    
    # 5. 向量检索
    print("\n--- 向量检索结果 ---")
    vector_results = retriever.search(query, top_k=10)
    for i, (doc, score, idx) in enumerate(vector_results):
        meta = metadata[idx]
        print(f"  {i+1}. 相似度: {score:.4f} | {meta['page_title']}")
    
    # 6. 重排序
    print("\n--- 重排序结果 ---")
    # 准备重排序的文档
    docs_to_rerank = [res[0] for res in vector_results]
    rerank_scores = cross_encoder.predict([(query, doc) for doc in docs_to_rerank])
    
    # 组合结果并排序
    reranked_results = list(zip(docs_to_rerank, rerank_scores, [res[2] for res in vector_results]))
    reranked_results.sort(key=lambda x: x[1], reverse=True)
    
    # 显示重排序结果
    for i, (doc, score, idx) in enumerate(reranked_results[:5]):
        meta = metadata[idx]
        print(f"  {i+1}. 重排序得分: {score:.4f} | {meta['page_title']}")


# --- 主入口 ---
if __name__ == "__main__":
    # 比较不同嵌入模型
    compare_embedding_models()
    
    # 混合检索示例
    hybrid_retrieval_example()