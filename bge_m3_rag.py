#!/usr/bin/env python3
"""
RAG系统使用BGE-M3模型示例
"""

import json 
import torch
import numpy as np
from pathlib import Path

# --- 导入 ---
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
import os

# ----------------
load_dotenv()

# --- 全局变量 ---
DATA_FILE_PATH = Path(__file__).parent / "Non-SmallCellLungCancer_2025.V5_EN.json"
OUTPUT_DIR = Path(__file__).parent / "rag_output"
OUTPUT_DIR.mkdir(exist_ok=True)


class BGEM3Retriever:
    """
    基于BGE-M3的检索器
    BGE-M3支持多种任务：嵌入、稀疏检索、多向量表示
    """
    def __init__(self, model_name='BAAI/bge-m3'):
        """
        初始化BGE-M3检索器
        """
        self.model_name = model_name
        # 加载BGE-M3模型
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.metadata = []
        
    def encode_texts_dense(self, texts):
        """
        使用BGE-M3生成密集向量表示
        """
        embeddings = self.model.encode(
            texts, 
            prompt_name="query",  # 可以指定提示类型
            normalize_embeddings=True,  # 归一化向量
            show_progress_bar=True
        )
        return embeddings.astype('float32')
        
    def encode_texts_sparse(self, texts):
        """
        使用BGE-M3生成稀疏向量表示（类似BM25）
        """
        sparse_embeddings = self.model.encode(
            texts,
            prompt_name="query",  # 可以指定提示类型
            return_sparse=True,  # 返回稀疏表示
            show_progress_bar=True
        )
        return sparse_embeddings
        
    def build_dense_index(self, documents, metadata=None):
        """
        构建密集向量索引
        """
        self.documents = documents
        self.metadata = metadata if metadata else [{}] * len(documents)
        
        # 对所有文档进行编码
        print(f"使用 {self.model_name} 编码 {len(documents)} 个文档...")
        doc_embeddings = self.encode_texts_dense(documents)
        
        # 创建Faiss索引
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 使用内积相似度
        
        # 添加到索引
        self.index.add(doc_embeddings)
        print(f"✅ 密集向量索引构建完成，包含 {len(documents)} 个文档")
        
    def search_dense(self, query, top_k=10):
        """
        使用密集向量进行搜索
        """
        if self.index is None:
            raise ValueError("索引未构建，请先调用build_dense_index方法")
            
        # 对查询进行编码
        query_embedding = self.encode_texts_dense([query])
        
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


def hybrid_retrieval_with_bge_m3():
    """
    使用BGE-M3进行混合检索的示例
    """
    print("=" * 80)
    print("使用BGE-M3进行混合检索")
    print("=" * 80)
    
    # 1. 加载数据
    print("1. 加载数据...")
    documents, metadata = load_guideline_pages()
    if not documents:
        print("❌ 没有加载到文档，退出。")
        return
    print(f"   -> 加载了 {len(documents)} 个文档")

    # 2. 初始化BGE-M3检索器
    print("\n2. 初始化BGE-M3检索器...")
    try:
        bge_m3_retriever = BGEM3Retriever('BAAI/bge-m3')
    except Exception as e:
        print(f"❌ 加载BGE-M3模型失败: {e}")
        print("请确保已安装模型: pip install -U sentence-transformers")
        return
        
    # 3. 构建索引
    print("\n3. 构建密集向量索引...")
    bge_m3_retriever.build_dense_index(documents, metadata)
    
    # 4. 测试查询
    test_queries = [
        "肺癌患者治疗方案",
        "非小细胞肺癌的诊断标准",
        "化疗药物的副作用管理"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n--- 查询 {i}: {query} ---")
        
        # 执行密集向量检索
        dense_results = bge_m3_retriever.search_dense(query, top_k=5)
        
        # 显示结果
        print("密集向量检索结果:")
        for j, (doc, score, idx) in enumerate(dense_results):
            meta = metadata[idx]
            print(f"  {j+1}. 相似度: {score:.4f}")
            print(f"     页面: {meta['page_number']} - {meta['page_title']}")
            print(f"     内容: {doc[:80]}...")
            print()


def compare_bge_models():
    """
    比较不同BGE模型的性能
    """
    print("=" * 80)
    print("比较不同BGE模型的性能")
    print("=" * 80)
    
    # 1. 加载数据
    documents, metadata = load_guideline_pages()
    if not documents:
        print("❌ 没有加载到文档，退出。")
        return
        
    # 为了演示，只使用前100个文档以加快处理速度
    documents = documents[:100]
    metadata = metadata[:100]
    
    # 2. 定义要测试的BGE模型
    bge_models = [
        'BAAI/bge-small-en',  # 小型英文模型
        'BAAI/bge-base-en',   # 基础英文模型
        # 'BAAI/bge-m3'       # M3模型（如果已安装）
    ]
    
    # 3. 测试查询
    query = "肺癌治疗指南"
    
    for model_name in bge_models:
        print(f"\n{'='*50}")
        print(f"测试模型: {model_name}")
        print(f"{'='*50}")
        
        try:
            # 初始化检索器
            retriever = BGEM3Retriever(model_name)
            retriever.build_dense_index(documents, metadata)
            
            # 执行检索
            results = retriever.search_dense(query, top_k=3)
            
            # 显示结果
            for i, (doc, score, idx) in enumerate(results):
                meta = metadata[idx]
                print(f"  {i+1}. 相似度: {score:.4f}")
                print(f"     页面: {meta['page_number']} - {meta['page_title']}")
                print(f"     内容: {doc[:80]}...")
                print()
                
        except Exception as e:
            print(f"❌ 测试模型 {model_name} 时出错: {e}")
            continue


# --- 主入口 ---
if __name__ == "__main__":
    # 混合检索示例
    hybrid_retrieval_with_bge_m3()
    
    # 模型比较示例
    # compare_bge_models()