#!/usr/bin/env python3
"""
RAG Test for NCCN NSCLC Guidelines using BM25 + CrossEncoder Reranker
集成Qwen API进行查询解析和增强
"""

import json 
import torch
import numpy as np
from pathlib import Path

# --- 导入 ---
from sentence_transformers import CrossEncoder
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


# --- 查询解析和增强模块 ---
def extract_entities_with_qwen(query):
    """
    使用Qwen API从复杂病例中提取关键医学实体
    """
    system_prompt = """
    你是一位专业的医学信息提取专家。请从以下临床病例描述中准确提取以下类型的医学实体：
    1. 患者基本信息：年龄、性别
    2. 诊断信息：疾病名称、病理类型
    3. 解剖位置：病变部位
    4. 分期信息：临床分期、病理分期
    5. 影像学表现：主要发现、影像特征
    6. 其他重要信息：治疗方案、并发症等
    
    请严格按照以下JSON格式返回结果：
    {
        "patient_info": {
            "age": "年龄数值",
            "gender": "性别"
        },
        "diagnosis": {
            "primary_diagnosis": "主要诊断",
            "histology": "病理类型",
            "location": "病变位置"
        },
        "stage": {
            "clinical_stage": "临床分期",
            "pathological_stage": "病理分期"
        },
        "imaging_findings": [
            "影像学发现1",
            "影像学发现2"
        ],
        "other_info": {
            "treatment": "治疗方案",
            "complications": "并发症"
        }
    }
    """

    user_prompt = f"请从以下临床病例中提取医学实体：\n\n{query}"

    try:
        completion = client.chat.completions.create(
            model="qwen-plus",  # 或者使用 qwen-max 获取更高精度
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # 降低随机性，提高一致性
            max_tokens=1024,
        )

        response_text = completion.choices[0].message.content
        # 尝试解析JSON
        try:
            entities = json.loads(response_text)
            return entities
        except json.JSONDecodeError:
            # 如果直接解析失败，尝试提取JSON部分
            import re

            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            else:
                print(f"无法解析API响应: {response_text}")
                return {}

    except Exception as e:
        print(f"API调用失败: {e}")
        return {}


def enhance_query_with_qwen(original_query, extracted_entities):
    """
    基于提取的实体生成结构化、语义丰富的查询
    """
    system_prompt = """
    你是一位专业的医学信息检索专家。请根据提取的医学实体信息，
    为以下临床病例生成最适合的检索查询语句。
    
    请遵循以下原则：
    1. 查询应简洁明了，突出关键医学信息
    2. 包含诊断、分期、位置等核心要素
    3. 使用标准医学术语
    4. 便于检索系统理解
    5. 用英文返回，便于后续处理
    
    请返回一个简短的查询语句，不要包含其他解释或说明。
    """

    # 构建用于增强的上下文信息
    context_info = []
    if extracted_entities.get("patient_info"):
        info = extracted_entities["patient_info"]
        if info.get("age"):
            context_info.append(f"{info['age']} years old")
        if info.get("gender"):
            context_info.append(info["gender"])

    if extracted_entities.get("diagnosis"):
        diag = extracted_entities["diagnosis"]
        if diag.get("primary_diagnosis"):
            context_info.append(diag["primary_diagnosis"])
        if diag.get("histology"):
            context_info.append(diag["histology"])
        if diag.get("location"):
            context_info.append(diag["location"])

    if extracted_entities.get("stage"):
        stage = extracted_entities["stage"]
        if stage.get("clinical_stage"):
            context_info.append(stage["clinical_stage"])

    # 构造增强查询
    context_str = " ".join(context_info)
    user_prompt = f"""
    原始查询: {original_query}
    
    提取的医学实体信息: {context_str}
    
    请基于以上信息，生成一个结构化、语义丰富的英文检索查询。
    """

    try:
        completion = client.chat.completions.create(
            model="qwen-plus",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,  # 适度随机性，保持多样性
            max_tokens=256,
        )

        enhanced_query = completion.choices[0].message.content.strip()
        return enhanced_query

    except Exception as e:
        print(f"API调用失败: {e}")
        # 返回原始查询作为后备
        return original_query


def generate_answer_with_rag_results(
    client, query: str, reranked_results: list, metadata: list, top_k: int = 5
):
    """
    使用RAG检索到的结果作为参考，生成基于NCCN指南的回答

    Args:
        client: OpenAI客户端实例
        query: 用户的原始查询
        reranked_results: 经过CrossEncoder重排序的结果
        metadata: 文档元数据
        top_k: 使用前k个结果作为参考，默认为5

    Returns:
        str: 生成的回答
    """
    # 获取前top_k个结果
    top_results = (
        reranked_results[:top_k] if len(reranked_results) >= top_k else reranked_results
    )

    # 构建参考内容
    reference_material = ""
    for i, (doc, ce_score, bm25_score, original_index) in enumerate(top_results):
        if original_index < len(metadata):
            meta = metadata[original_index]
            reference_material += f"参考文档 {i + 1} (相关性分数: {ce_score:.4f}):\n"
            reference_material += f"页面编号: {meta['page_number']}\n"
            reference_material += f"页面标题: {meta['page_title']}\n"
            reference_material += f"内容摘要: {doc}\n"
            reference_material += (
                f"完整内容: {meta['full_content'][:1000]}...\n\n"  # 限制长度避免过长
            )

    system_prompt = """
    您是一位专业的肿瘤学专家，特别是非小细胞肺癌领域的权威。您熟悉NCCN指南的所有细节，并能准确引用指南内容。
    
    您的任务是根据提供的NCCN指南参考材料，回答用户的临床问题。请遵循以下原则：
    
    1. 严格基于提供的参考材料回答问题，不要编造内容
    2. 如果参考材料中没有相关信息，请明确说明
    3. 引用指南内容时，要注明来源页面
    4. 回答应条理清晰，专业准确
    5. 回答应包括相关的治疗建议和指南依据
    6. 使用中文回答，医学术语使用英文原文并加中文注释
    """

    user_prompt = f"""
    用户问题: {query}
    
    请参考以下NCCN指南内容回答上述问题:
    
    {reference_material}
    """

    try:
        completion = client.chat.completions.create(
            model="qwen-plus",  # 使用qwen-plus模型
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # 保持较低的随机性确保准确性
            max_tokens=2048,  # 允许较长的回答
        )

        answer = completion.choices[0].message.content.strip()
        return answer

    except Exception as e:
        error_msg = f"生成回答时出错: {e}"
        print(error_msg)
        return error_msg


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
    tokenized_corpus = [tokenize(doc) for doc in documents]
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


def make_serializable(obj):
    """将对象转换为可 JSON 序列化的格式"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        else:
            return obj.tolist()
    elif isinstance(obj, dict):
        return {key: make_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(item) for item in obj]
    return obj


def save_rag_results_to_markdown(
    query, bm25_results, reranked_results, metadata, answer, output_file_path
):
    """保存完整的 RAG 结果到 Markdown 文件"""
    try:
        # 生成 Markdown 内容
        md_content = f"# RAG 查询结果\n\n"
        md_content += f"**查询**: {query}\n\n"
        md_content += f"**增强后的查询**: {query}\n\n"
        md_content += f"---\n\n"

        # 添加生成的回答部分
        md_content += f"## 生成的回答\n\n"
        md_content += f"{answer}\n\n"
        md_content += f"---\n\n"

        # 添加 BM25 检索结果
        md_content += f"## BM25 检索结果\n\n"
        md_content += f"| 排名 | BM25得分 | 页面编号 | 页面标题 | 摘要内容 |\n"
        md_content += f"|------|----------|----------|----------|----------|\n"

        for i, (doc, score, idx) in enumerate(bm25_results):
            if idx < len(metadata):  # 确保索引有效
                meta = metadata[idx]
                # 确保分数是 Python 原生类型
                converted_score = (
                    float(score)
                    if isinstance(score, (np.floating, torch.Tensor))
                    else score
                )
                md_content += f"| {i + 1} | {converted_score:.4f} | {meta['page_number']} | {meta['page_title']} | {doc[:100]}... |\n"
        md_content += "\n"

        # 添加重排序结果
        md_content += f"## CrossEncoder 重排序结果\n\n"
        md_content += f"| 排名 | CE得分 | BM25得分 | 页面编号 | 页面标题 | 摘要内容 |\n"
        md_content += f"|------|--------|----------|----------|----------|----------|\n"

        for i, (doc, ce_score, bm25_score, original_index) in enumerate(reranked_results):
            if original_index < len(metadata):  # 确保索引有效
                meta = metadata[original_index]
                # 确保分数是 Python 原生类型
                converted_ce_score = (
                    float(ce_score)
                    if isinstance(ce_score, (np.floating, torch.Tensor))
                    else ce_score
                )
                converted_bm25_score = (
                    float(bm25_score)
                    if isinstance(bm25_score, (np.floating, torch.Tensor))
                    else bm25_score
                )
                md_content += f"| {i + 1} | {converted_ce_score:.4f} | {converted_bm25_score:.4f} | {meta['page_number']} | {meta['page_title']} | {doc[:100]}... |\n"
        md_content += "\n"

        # 写入 Markdown 文件
        md_file_path = output_file_path.with_suffix('.md')
        with open(md_file_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        print(f"✅ RAG results saved to Markdown file: {md_file_path}")

    except Exception as e:
        print(f"❌ Error saving results to Markdown file: {e}")


# --- 主测试函数 - 集成Qwen API ---
def test_rag_pipeline_with_qwen_enhancement():
    """Test the full RAG pipeline with Qwen API enhancement"""
    print("=" * 80)
    print("RAG TEST: NCCN NSCLC Guidelines (BM25 + CrossEncoder Reranker)")
    print("WITH QWEN API QUERY ENHANCEMENT")
    print("=" * 80)
    try:
        # 1. 加载数据
        print("1. Loading guideline data...")
        documents, metadata = load_guideline_pages()
        if not documents:
            print("❌ No documents loaded. Exiting.")
            return
        print(f"   -> Loaded {len(documents)} documents.")

        # 2. 初始化 CrossEncoder 模型
        print("\n2. Loading CrossEncoder model: BAAI/bge-reranker-v2-m3...")
        cross_encoder_model = CrossEncoder("BAAI/bge-reranker-v2-m3")
        print("   ✅ CrossEncoder model loaded.")

        # 3. 创建 BM25 索引
        print("\n3. Creating BM25 index...")
        bm25_index, _ = create_bm25_index(documents)

        # --- BM25 参数 ---
        BM25_TOP_K = 30  # BM25 先检索出 30 篇文档
        # --- Reranker 参数 ---
        RERANKER_TOP_K = 10  # Reranker 再从这 30 篇里选出 10 篇
        print(f"\n4. Testing {len(test_queries)} queries...")
        print(f"   -> BM25 retrieves top {BM25_TOP_K}")
        print(f"   -> CrossEncoder reranks to top {RERANKER_TOP_K}")

        for i, query in enumerate(test_queries, 1):
            print(f"\n{'=' * 80}")
            print(f"QUERY {i}/{len(test_queries)}: {query[:100]}...")
            print(f"{'=' * 80}")

            try:
                # --- 第一步：使用Qwen API解析查询实体 ---
                print("🔍 Step 1: Extracting medical entities with Qwen API...")
                extracted_entities = extract_entities_with_qwen(query)
                print(
                    f"   Extracted entities: {json.dumps(extracted_entities, ensure_ascii=False, indent=2)}"
                )

                # --- 第二步：使用Qwen API增强查询 ---
                print("✨ Step 2: Enhancing query with Qwen API...")
                enhanced_query = enhance_query_with_qwen(query, extracted_entities)
                print(f"   Enhanced query: {enhanced_query}")

                # --- 第三步：使用增强后的查询进行正常RAG流程 ---
                print(f"\n--- BM25 Retrieval (Top {BM25_TOP_K}) ---")
                bm25_results = bm25_search(
                    bm25_index, enhanced_query, documents, top_k=BM25_TOP_K
                )
                if not bm25_results:
                    print("   ❌ No documents found by BM25.")
                    continue
                print(f"   Found {len(bm25_results)} documents with BM25 scores > 0.")
                # 简单展示前 3 个 BM25 结果
                for j, (doc, score, idx) in enumerate(bm25_results[:3]):
                    print(
                        f"   {j + 1}. [BM25: {score:.4f}] Page {metadata[idx]['page_number']}: {metadata[idx]['page_title'][:30]}..."
                    )

                # --- 步骤 4: CrossEncoder 重排序 ---
                print(f"\n--- CrossEncoder Reranking (Top {RERANKER_TOP_K}) ---")
                reranked_results = rerank_documents_with_cross_encoder(
                    cross_encoder_model,
                    enhanced_query,
                    bm25_results,
                    top_k=RERANKER_TOP_K,
                )
                if not reranked_results:
                    print("   ❌ No documents returned by reranker.")
                    continue

                # --- 步骤 5: 展示最终结果 ---
                print(f"\n--- FINAL RAG RESULTS (Top {len(reranked_results)}) ---")
                print(
                    f"{'Rank':<5} | {'CE Score':<10} | {'BM25 Score':<10} | {'Page Info'}"
                )
                print("-" * 60)
                for rank, (doc, ce_score, bm25_score, original_index) in enumerate(
                    reranked_results, 1
                ):
                    meta = metadata[original_index]
                    print(
                        f"{rank:<5} | {ce_score:<10.4f} | {bm25_score:<10.4f} | P.{meta['page_number']} - {meta['page_title']}"
                    )
                print("-" * 60)

                # --- 保存完整结果到文件 ---
                output_file_name = f"rag_result_query_{i}_{query.replace(' ', '_').replace('/', '_')[:50]}.json"
                output_file_path = OUTPUT_DIR / output_file_name
                
                try:
                    # 准备要保存的数据
                    results_to_save = {
                        "query": query,
                        "enhanced_query": enhanced_query,
                        "bm25_results": [
                            {
                                "document": doc,
                                "score": float(score),
                                "original_index": idx,
                                "page_info": {
                                    "page_number": metadata[idx]["page_number"],
                                    "page_title": metadata[idx]["page_title"]
                                } if idx < len(metadata) else None
                            } for doc, score, idx in bm25_results
                        ],
                        "reranked_results": [
                            {
                                "document": doc,
                                "ce_score": float(ce_score),
                                "bm25_score": float(bm25_score),
                                "original_index": original_index,
                                "page_info": {
                                    "page_number": metadata[original_index]["page_number"],
                                    "page_title": metadata[original_index]["page_title"]
                                } if original_index < len(metadata) else None
                            } for doc, ce_score, bm25_score, original_index in reranked_results
                        ],
                        "extracted_entities": extracted_entities
                    }
                    
                    # 保存为JSON文件
                    with open(output_file_path, "w", encoding="utf-8") as f:
                        json.dump(make_serializable(results_to_save), f, ensure_ascii=False, indent=2)
                    
                    print(f"✅ Results saved to {output_file_path}")
                    
                except Exception as e:
                    print(f"❌ Error saving results: {e}")

                # --- 新增：使用RAG结果生成回答 ---
                print("\n--- 基于RAG结果生成专业回答 ---")
                answer = generate_answer_with_rag_results(
                    client, query, reranked_results, metadata, top_k=5
                )
                print("生成的回答:")
                print(answer)
                print("-" * 60)

                # --- 保存Markdown格式的结果 ---
                save_rag_results_to_markdown(
                    query, bm25_results, reranked_results, metadata, answer, output_file_path
                )

                # --- 将回答也保存到结果文件中 ---
                try:
                    # 读取之前保存的JSON文件
                    with open(output_file_path, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)

                    # 添加回答到数据中
                    existing_data["generated_answer"] = answer

                    # 重新写入文件
                    with open(output_file_path, "w", encoding="utf-8") as f:
                        json.dump(existing_data, f, ensure_ascii=False, indent=2)

                    print(f"✅ 回答已添加到 {output_file_path}")
                except Exception as e:
                    print(f"❌ 保存回答时出错: {e}")

            except Exception as e:
                print(f"❌ Error processing query '{query}': {e}")
                import traceback

                traceback.print_exc()
                continue

            # --- 可选：在每个查询后打印当前显存使用情况 ---
            if torch.cuda.is_available():
                print(
                    f"\n[GPU Mem] Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB | Reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB"
                )
            # -----------------------------------

        print(f"\n{'=' * 80}")
        print("RAG TEST WITH QWEN ENHANCEMENT COMPLETED SUCCESSFULLY")
        print(f"{'=' * 80}")

    except Exception as e:
        print(f"❌ Fatal error during test: {e}")
        import traceback

        traceback.print_exc()


# --- 测试查询 (保持原有不变) ---
test_queries = [
    "您是一位为多学科团队（MDT）会议设计的AI助手，您的知识库基于NCCN非小细胞肺癌指南知识图谱。您当前扮演的角色是胸外科医生。请分析以下病例并提供您的专业建议：患者为70岁男性沈先生，诊断为右肺上叶鳞癌。其胸部CT显示右肺上叶前段有30x20mm肿块及右侧肺门纵隔淋巴结肿大；脑部MRI见双侧大脑半球多发出血灶；PET-CT进一步明确右肺上叶肿块为高代谢病灶，右侧肺门、纵隔（2R, 4R, 7区）淋巴结高代谢（符合N2转移），且对侧（左侧）肺门及锁骨上区淋巴结亦呈高代谢（符合N3转移）。根据上述发现，患者的临床分期被评估为 IIIB期 (cT1c N3 M0)，脑部情况待进一步明确。基于此 IIIB期 (cT1c N3 M0) 的分期，并结合您所掌握的NCCN指南知识，请提供一份外科医生的专业意见，内容需重点阐述以下两点：从外科角度讨论此病例的可切除性。以及推荐后续的治疗步骤，并详细说明其NCCN指南依据。",
]

# --- 主入口 ---
if __name__ == "__main__":
    test_rag_pipeline_with_qwen_enhancement()
