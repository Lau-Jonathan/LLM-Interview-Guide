# RAG 系统详解

## 目录
- [1. RAG基础](#1-rag基础)
- [2. 文档处理](#2-文档处理)
- [3. Embedding与向量化](#3-embedding与向量化)
- [4. 向量数据库](#4-向量数据库)
- [5. 检索策略](#5-检索策略)
- [6. 生成与优化](#6-生成与优化)
- [7. 评估与调优](#7-评估与调优)

---

## 1. RAG基础

### Q1: 什么是RAG？为什么需要RAG？

**答案：**

**RAG（Retrieval-Augmented Generation）= 检索增强生成**

```
┌─────────────────────────────────────────────────────────┐
│                    RAG 工作流程                          │
├─────────────────────────────────────────────────────────┤
│                                                         │
│   用户查询 ──────▶ 检索器 ──────▶ 相关文档              │
│                       │              │                  │
│                       │              ▼                  │
│                       │         ┌─────────┐            │
│                       └────────▶│   LLM   │            │
│                                 └────┬────┘            │
│                                      │                  │
│                                      ▼                  │
│                                   生成答案              │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**为什么需要RAG：**

| 问题 | RAG如何解决 |
|------|------------|
| LLM知识过时 | 检索最新文档 |
| 幻觉问题 | 基于真实文档生成 |
| 领域知识不足 | 注入专业知识库 |
| 无法引用来源 | 可追溯到原文档 |
| 隐私数据 | 私有数据不需训练 |

### Q2: RAG vs Fine-tuning，如何选择？

**答案：**

| 维度 | RAG | Fine-tuning |
|------|-----|-------------|
| 知识更新 | 实时更新 | 需要重新训练 |
| 成本 | 低（无需训练） | 高（需要GPU） |
| 可解释性 | 高（可追溯来源） | 低 |
| 适用场景 | 知识密集型 | 行为/风格调整 |
| 延迟 | 较高（需检索） | 较低 |
| 幻觉控制 | 较好 | 一般 |

**决策矩阵：**
```
需要最新/动态信息？     ──▶ RAG
需要改变模型行为/风格？ ──▶ Fine-tuning
需要私有知识但不能训练？──▶ RAG
需要复杂推理能力？      ──▶ Fine-tuning + RAG
```

### Q3: RAG的完整架构是什么？

**答案：**

```
                        ┌─────────────────────────────┐
                        │      Offline Indexing       │
                        ├─────────────────────────────┤
                        │                             │
    Documents ─────────▶│  Load ─▶ Split ─▶ Embed   │
                        │              │              │
                        │              ▼              │
                        │      Vector Database        │
                        └─────────────┬───────────────┘
                                      │
                        ┌─────────────┴───────────────┐
                        │      Online Retrieval       │
                        ├─────────────────────────────┤
                        │                             │
    Query ─────────────▶│  Embed ─▶ Search ─▶ Rank  │
                        │              │              │
                        │              ▼              │
                        │       Top-K Documents       │
                        └─────────────┬───────────────┘
                                      │
                        ┌─────────────┴───────────────┐
                        │        Generation           │
                        ├─────────────────────────────┤
                        │                             │
    Query + Docs ──────▶│  Prompt ─▶ LLM ─▶ Answer  │
                        │                             │
                        └─────────────────────────────┘
```

**核心组件：**
1. **Document Loader**：加载各种格式文档
2. **Text Splitter**：文档分块
3. **Embedding Model**：文本向量化
4. **Vector Store**：向量存储和检索
5. **Retriever**：检索策略
6. **LLM**：生成答案

---

## 2. 文档处理

### Q4: 什么是Chunking？为什么需要分块？

**答案：**

**Chunking = 将长文档切分成小块**

**为什么需要：**
1. LLM上下文窗口有限
2. Embedding模型有最大长度限制
3. 小块更精确匹配查询
4. 减少噪声信息

**分块策略对比：**

| 策略 | 说明 | 优点 | 缺点 |
|------|------|------|------|
| 固定大小 | 按字符/token数切分 | 简单快速 | 可能切断语义 |
| 句子分割 | 按句子边界切分 | 保持句子完整 | 块大小不均 |
| 段落分割 | 按段落切分 | 保持段落语义 | 段落可能太长/太短 |
| 递归分割 | 多级分隔符递归 | 灵活 | 实现复杂 |
| 语义分割 | 基于语义相似度 | 语义完整 | 计算开销大 |

### Q5: Chunk Size如何选择？

**答案：**

**影响因素：**
```
Chunk Size 选择考虑：
├── Embedding模型最大长度
├── 检索精度需求
├── 文档类型
└── 上下文窗口利用率
```

**经验值：**

| 场景 | Chunk Size | Overlap |
|------|-----------|---------|
| 精确问答 | 256-512 | 50-100 |
| 通用检索 | 512-1024 | 100-200 |
| 长文档摘要 | 1024-2048 | 200-400 |
| 代码检索 | 按函数/类 | 0 |

**Overlap的作用：**
```python
# 没有overlap，可能切断关键信息
chunk1 = "张三是北京人"
chunk2 = "他在清华大学工作"  # "他"指代丢失

# 有overlap，保持上下文连贯
chunk1 = "张三是北京人，他在清华大学"
chunk2 = "他在清华大学工作"  # 保持指代关系
```

### Q6: 如何处理表格、图片等复杂文档？

**答案：**

**表格处理：**
```python
# 方法1: 转换为Markdown格式
| 姓名 | 年龄 | 城市 |
|------|------|------|
| 张三 | 25   | 北京 |

# 方法2: 转换为自然语言
"张三，年龄25岁，来自北京。"

# 方法3: 保留结构化信息
{
    "type": "table",
    "headers": ["姓名", "年龄", "城市"],
    "rows": [["张三", "25", "北京"]]
}
```

**图片处理：**
```python
# 方法1: OCR提取文字
from PIL import Image
import pytesseract
text = pytesseract.image_to_string(image)

# 方法2: 多模态模型描述
from transformers import BlipProcessor, BlipForConditionalGeneration
description = model.generate(image)

# 方法3: 图片Embedding
# 使用CLIP等模型直接嵌入图片
```

**PDF处理：**
```python
# 使用专业工具
from unstructured.partition.pdf import partition_pdf

elements = partition_pdf(
    filename="document.pdf",
    strategy="hi_res",  # 高精度模式
    infer_table_structure=True,  # 推断表格结构
)
```

### Q7: 文档分块的代码实现

**答案：**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 递归字符分割器（推荐）
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    length_function=len,
)

chunks = splitter.split_text(document)

# 语义分割器
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

semantic_splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=95,
)

semantic_chunks = semantic_splitter.split_text(document)
```

---

## 3. Embedding与向量化

### Q8: 什么是Embedding？常用的Embedding模型有哪些？

**答案：**

**Embedding = 将文本转换为稠密向量表示**

```python
# 文本 → 向量
"你好世界" → [0.1, -0.2, 0.3, ..., 0.5]  # 通常768或1536维
```

**常用Embedding模型：**

| 模型 | 维度 | 特点 | 适用场景 |
|------|------|------|---------|
| OpenAI text-embedding-3 | 1536/3072 | 效果好，需API | 通用 |
| BGE (BAAI) | 768/1024 | 中文效果好 | 中文场景 |
| E5 | 768/1024 | 多语言 | 多语言场景 |
| GTE (Alibaba) | 768/1024 | 效果好 | 通用 |
| Jina Embeddings | 768 | 长文本支持 | 长文档 |
| Cohere Embed | 1024 | 多语言 | 企业应用 |

**选择建议：**
```
中文为主 → BGE / GTE
多语言   → E5 / Cohere
长文档   → Jina / BGE-M3
成本敏感 → 开源模型
效果优先 → OpenAI / Cohere
```

### Q9: 如何评估Embedding模型的质量？

**答案：**

**评估指标：**

1. **检索指标**
```python
# Recall@K: 前K个结果中包含正确答案的比例
recall_at_k = num_relevant_in_top_k / total_relevant

# MRR (Mean Reciprocal Rank): 第一个正确答案位置的倒数
mrr = 1 / rank_of_first_relevant

# NDCG: 考虑排名位置的相关性得分
```

2. **语义相似度**
```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('BAAI/bge-large-zh-v1.5')

# 计算相似句子的相似度
sim1 = util.cos_sim(model.encode("今天天气很好"), model.encode("今日天气不错"))
# 应该接近1

# 计算不相关句子的相似度
sim2 = util.cos_sim(model.encode("今天天气很好"), model.encode("我喜欢吃苹果"))
# 应该接近0
```

**MTEB排行榜：**
```
访问 https://huggingface.co/spaces/mteb/leaderboard
查看各模型在不同任务上的表现
```

### Q10: Query和Document使用相同的Embedding吗？

**答案：**

**两种策略：**

**1. 对称Embedding（相同模型）**
```python
# Query和Document使用相同的嵌入
query_embedding = model.encode(query)
doc_embedding = model.encode(document)
```
- 适用：短文本、问答对相似的场景
- 代表：Sentence-BERT

**2. 非对称Embedding（不同处理）**
```python
# 使用不同的指令前缀
query_embedding = model.encode(f"query: {query}")
doc_embedding = model.encode(f"passage: {document}")

# 或使用不同的模型
query_embedding = query_encoder.encode(query)
doc_embedding = doc_encoder.encode(document)
```
- 适用：Query短、Document长的场景
- 代表：E5、BGE（推荐添加指令前缀）

**BGE使用示例：**
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('BAAI/bge-large-zh-v1.5')

# 查询需要添加指令
query_embedding = model.encode("为这个句子生成表示以用于检索相关文章：什么是机器学习")

# 文档直接编码
doc_embedding = model.encode("机器学习是人工智能的一个分支...")
```

---

## 4. 向量数据库

### Q11: 常用的向量数据库有哪些？如何选择？

**答案：**

| 数据库 | 类型 | 特点 | 适用场景 |
|--------|------|------|---------|
| FAISS | 库 | Meta开源，性能好 | 本地/研究 |
| Chroma | 嵌入式 | 轻量，易用 | 原型开发 |
| Milvus | 分布式 | 可扩展，功能全 | 生产环境 |
| Pinecone | 云服务 | 托管服务 | 快速上线 |
| Weaviate | 开源 | 支持混合搜索 | 需要多模态 |
| Qdrant | 开源 | Rust实现，高性能 | 性能敏感 |
| pgvector | 扩展 | PostgreSQL扩展 | 已有PG |

**选择建议：**
```
快速原型 → Chroma
生产环境 → Milvus / Qdrant
不想运维 → Pinecone
已有PG   → pgvector
研究项目 → FAISS
```

### Q12: FAISS的索引类型有哪些？

**答案：**

| 索引类型 | 说明 | 特点 |
|---------|------|------|
| Flat | 暴力搜索 | 100%准确，慢 |
| IVF | 倒排索引 | 聚类后搜索 |
| HNSW | 图索引 | 高召回，内存大 |
| PQ | 乘积量化 | 压缩向量，省内存 |
| IVF_PQ | IVF + PQ | 平衡速度和内存 |

**索引选择：**
```python
import faiss

# 小数据量（<10万）：Flat
index = faiss.IndexFlatL2(dimension)

# 中等数据量（10万-100万）：IVF
nlist = 100  # 聚类数
index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

# 大数据量（>100万）：HNSW
index = faiss.IndexHNSWFlat(dimension, 32)  # 32是连接数

# 超大数据量+内存限制：IVF_PQ
index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m, 8)
```

### Q13: 相似度度量方法有哪些？

**答案：**

**1. 余弦相似度（Cosine Similarity）**
```python
cos_sim = (A · B) / (||A|| × ||B||)
# 范围：[-1, 1]
# 适用：文本相似度（推荐）
```

**2. 欧氏距离（L2 Distance）**
```python
l2_dist = sqrt(sum((A - B)²))
# 范围：[0, ∞)
# 适用：归一化后的向量
```

**3. 点积（Inner Product）**
```python
dot_product = A · B
# 范围：(-∞, ∞)
# 适用：向量已归一化时等价于余弦相似度
```

**选择建议：**
```
大多数情况 → 余弦相似度
已归一化   → 点积（更快）
需要考虑模长 → 欧氏距离
```

### Q14: ANN（近似最近邻）的原理是什么？

**答案：**

**为什么需要ANN：**
- 精确最近邻搜索：O(n)，太慢
- ANN：O(log n)，略微牺牲准确率换取速度

**HNSW（Hierarchical Navigable Small World）原理：**

```
              层3: ○───────────────○
                   │               │
              层2: ○───○───────○───○
                   │   │       │   │
              层1: ○─○─○─○───○─○─○─○
                   │ │ │ │   │ │ │ │
              层0: ○○○○○○○○○○○○○○○○  (所有点)

搜索过程：
1. 从最高层的入口点开始
2. 在当前层贪心移动到最近点
3. 下降到下一层
4. 重复直到最底层
```

**IVF（Inverted File Index）原理：**
```
1. 将向量空间聚类成N个簇
2. 每个向量分配到最近的簇
3. 搜索时：
   - 找到Query最近的k个簇
   - 只在这k个簇内搜索
```

---

## 5. 检索策略

### Q15: 有哪些检索策略？

**答案：**

**1. 稠密检索（Dense Retrieval）**
```python
# 使用Embedding向量相似度
query_vec = embed(query)
results = vector_db.similarity_search(query_vec, k=5)
```

**2. 稀疏检索（Sparse Retrieval）**
```python
# BM25等传统方法
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi(corpus)
scores = bm25.get_scores(query_tokens)
```

**3. 混合检索（Hybrid Search）**
```python
# 结合稠密和稀疏
dense_results = dense_retriever.search(query)
sparse_results = sparse_retriever.search(query)
final_results = merge(dense_results, sparse_results)
```

**对比：**

| 方法 | 优点 | 缺点 |
|------|------|------|
| 稠密 | 语义理解好 | 需要Embedding模型 |
| 稀疏 | 精确匹配好，快 | 无法理解语义 |
| 混合 | 兼顾两者优点 | 实现复杂 |

### Q16: 什么是Re-ranking？为什么需要？

**答案：**

**Re-ranking = 对初步检索结果重新排序**

```
Query ──▶ 初步检索(Top 100) ──▶ Re-ranker ──▶ 最终结果(Top 5)
              │                      │
              │                      ▼
         快速但粗糙            精细但慢
        (bi-encoder)        (cross-encoder)
```

**为什么需要：**
1. 初步检索快但精度有限
2. Re-ranker能更精确地评估Query-Document相关性
3. Cross-encoder效果更好但太慢，只能用于少量候选

**实现：**
```python
from sentence_transformers import CrossEncoder

# 初步检索
candidates = retriever.search(query, k=100)

# Re-ranking
reranker = CrossEncoder('BAAI/bge-reranker-large')
pairs = [[query, doc.text] for doc in candidates]
scores = reranker.predict(pairs)

# 按分数重排
reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
final_results = reranked[:5]
```

### Q17: 如何处理多跳问答？

**答案：**

**多跳问答：需要多次检索才能回答的问题**

例如："姚明的妻子身高多少？"
1. 第一跳：姚明的妻子是谁？→ 叶莉
2. 第二跳：叶莉身高多少？→ 190cm

**实现策略：**

**1. Query分解**
```python
def decompose_query(query):
    """使用LLM分解复杂问题"""
    prompt = f"将以下问题分解成子问题：{query}"
    sub_queries = llm.generate(prompt)
    return sub_queries

# 示例
query = "姚明的妻子身高多少？"
sub_queries = decompose_query(query)
# ["姚明的妻子是谁？", "她的身高是多少？"]
```

**2. 迭代检索**
```python
def iterative_retrieval(query, max_hops=3):
    context = ""
    for i in range(max_hops):
        # 检索相关文档
        docs = retriever.search(query + context)
        context += docs[0].text

        # 检查是否能回答
        if can_answer(query, context):
            break

        # 生成跟进问题
        query = generate_followup(query, context)

    return generate_answer(query, context)
```

**3. 图结构检索（GraphRAG）**
```
构建知识图谱：
姚明 ──妻子──▶ 叶莉 ──身高──▶ 190cm

检索时沿着关系遍历
```

### Q18: 检索优化的技巧有哪些？

**答案：**

**1. Query改写/扩展**
```python
def expand_query(query):
    """使用LLM扩展查询"""
    prompt = f"""
    原始查询：{query}
    请生成3个相关的搜索查询：
    """
    expanded = llm.generate(prompt)
    return [query] + expanded
```

**2. HyDE（Hypothetical Document Embeddings）**
```python
def hyde_retrieval(query):
    """先生成假设答案，再用假设答案检索"""
    # 生成假设文档
    hypothetical_doc = llm.generate(f"请回答：{query}")

    # 用假设文档的embedding检索
    doc_embedding = embed(hypothetical_doc)
    results = vector_db.search(doc_embedding)

    return results
```

**3. 父文档检索**
```python
# 存储时：小chunk用于检索，大chunk用于返回
small_chunks = split(doc, size=200)
large_chunks = split(doc, size=1000)

# 建立映射
for small in small_chunks:
    small.parent = find_parent(small, large_chunks)

# 检索时：用小chunk匹配，返回大chunk
matched_small = search(query)
return [s.parent for s in matched_small]
```

**4. 元数据过滤**
```python
# 添加元数据
doc.metadata = {
    "source": "技术文档",
    "date": "2024-01",
    "category": "机器学习"
}

# 检索时过滤
results = vector_db.search(
    query,
    filter={"category": "机器学习", "date": {"$gte": "2024-01"}}
)
```

---

## 6. 生成与优化

### Q19: RAG的Prompt如何设计？

**答案：**

**基础模板：**
```python
RAG_PROMPT = """
基于以下参考信息回答问题。如果参考信息中没有相关内容，请说"根据已有信息无法回答"。

参考信息：
{context}

问题：{question}

回答：
"""
```

**高级模板：**
```python
RAG_PROMPT_ADVANCED = """
你是一个专业的问答助手。请根据提供的参考资料回答用户问题。

## 要求
1. 只使用参考资料中的信息
2. 如果资料不足以回答，明确说明
3. 引用来源，格式如 [来源1]
4. 回答要简洁准确

## 参考资料
{context}

## 用户问题
{question}

## 回答
"""
```

**上下文格式化：**
```python
def format_context(docs):
    context = ""
    for i, doc in enumerate(docs, 1):
        context += f"[来源{i}] {doc.metadata.get('title', '未知')}\n"
        context += f"{doc.text}\n\n"
    return context
```

### Q20: 如何减少RAG中的幻觉？

**答案：**

**1. 提高检索质量**
```python
# 使用更好的embedding模型
# 优化chunking策略
# 添加re-ranking
```

**2. Prompt约束**
```python
prompt = """
只能使用以下参考信息回答。
如果参考信息不足，必须回答"无法根据现有信息回答"。
不要编造任何信息。

参考信息：{context}
"""
```

**3. 引用验证**
```python
def verify_answer(answer, context):
    """检查答案是否有据可查"""
    prompt = f"""
    答案：{answer}
    参考资料：{context}

    检查答案中的每个事实陈述是否都能在参考资料中找到依据。
    如果有无法验证的陈述，请指出。
    """
    verification = llm.generate(prompt)
    return verification
```

**4. 置信度评估**
```python
def assess_confidence(query, context, answer):
    """评估答案的置信度"""
    prompt = f"""
    问题：{query}
    参考资料：{context}
    答案：{answer}

    请评估这个答案的置信度（1-5分）：
    1分：完全无法从参考资料得出
    5分：完全基于参考资料，逻辑清晰
    """
    score = llm.generate(prompt)
    return score
```

### Q21: 如何优化RAG的响应速度？

**答案：**

**1. 异步并行**
```python
import asyncio

async def parallel_rag(query):
    # 并行执行embedding和其他预处理
    embedding_task = asyncio.create_task(embed_async(query))
    preprocess_task = asyncio.create_task(preprocess_query(query))

    query_vec, processed_query = await asyncio.gather(
        embedding_task, preprocess_task
    )

    # 检索
    docs = await vector_db.search_async(query_vec)

    return docs
```

**2. 缓存策略**
```python
from functools import lru_cache
import hashlib

# 缓存embedding结果
@lru_cache(maxsize=10000)
def cached_embed(text):
    return embed_model.encode(text)

# 缓存检索结果
class RAGCache:
    def __init__(self):
        self.cache = {}

    def get_or_search(self, query):
        key = hashlib.md5(query.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        result = retriever.search(query)
        self.cache[key] = result
        return result
```

**3. 流式输出**
```python
def stream_rag_response(query):
    # 快速返回检索结果
    docs = retriever.search(query)
    yield f"找到 {len(docs)} 个相关文档...\n"

    # 流式生成答案
    prompt = format_prompt(query, docs)
    for chunk in llm.stream(prompt):
        yield chunk
```

---

## 7. 评估与调优

### Q22: 如何评估RAG系统的效果？

**答案：**

**评估维度：**

```
RAG评估
├── 检索评估
│   ├── Recall@K
│   ├── Precision@K
│   ├── MRR
│   └── NDCG
├── 生成评估
│   ├── 准确性（Faithfulness）
│   ├── 相关性（Relevance）
│   └── 完整性（Completeness）
└── 端到端评估
    ├── 答案正确率
    └── 用户满意度
```

**检索指标计算：**
```python
def evaluate_retrieval(queries, ground_truths, k=5):
    recall_scores = []
    mrr_scores = []

    for query, truth in zip(queries, ground_truths):
        retrieved = retriever.search(query, k=k)
        retrieved_ids = [doc.id for doc in retrieved]

        # Recall@K
        hits = len(set(retrieved_ids) & set(truth))
        recall = hits / len(truth)
        recall_scores.append(recall)

        # MRR
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in truth:
                mrr_scores.append(1 / (i + 1))
                break
        else:
            mrr_scores.append(0)

    return {
        "recall@k": sum(recall_scores) / len(recall_scores),
        "mrr": sum(mrr_scores) / len(mrr_scores)
    }
```

**使用RAGAS评估：**
```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

# 准备数据
data = {
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
}

# 评估
results = evaluate(
    dataset=data,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)
print(results)
```

### Q23: RAG系统如何调优？

**答案：**

**调优清单：**

| 问题 | 可能原因 | 解决方案 |
|------|---------|---------|
| 检索不相关 | Chunk太大/太小 | 调整chunk size |
| 检索不相关 | Embedding模型差 | 换更好的模型 |
| 答案不准确 | 检索结果噪声多 | 添加re-ranking |
| 答案不完整 | Top-K太小 | 增加检索数量 |
| 答案有幻觉 | Prompt约束弱 | 加强prompt |
| 响应太慢 | 检索/生成慢 | 缓存/异步/流式 |

**A/B测试框架：**
```python
class RAGExperiment:
    def __init__(self):
        self.configs = {
            "baseline": {"chunk_size": 500, "top_k": 5},
            "variant_a": {"chunk_size": 300, "top_k": 5},
            "variant_b": {"chunk_size": 500, "top_k": 10},
        }

    def run_experiment(self, test_queries):
        results = {}
        for name, config in self.configs.items():
            rag = build_rag(config)
            scores = evaluate(rag, test_queries)
            results[name] = scores
        return results
```

---

## 完整RAG实现示例

```python
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

# 1. 加载文档
loader = PyPDFLoader("document.pdf")
documents = loader.load()

# 2. 分块
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(documents)

# 3. 向量化和存储
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-zh-v1.5"
)
vectorstore = Chroma.from_documents(chunks, embeddings)

# 4. 构建检索器
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# 5. 构建RAG Chain
llm = ChatOpenAI(model="gpt-4")
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# 6. 查询
result = qa_chain({"query": "什么是机器学习？"})
print(result["result"])
print("来源：", result["source_documents"])
```

---

## 总结

RAG系统的核心要点：

1. **文档处理**：选择合适的chunking策略
2. **Embedding**：选择适合场景的模型
3. **向量数据库**：根据规模选择合适的数据库和索引
4. **检索策略**：混合检索 + Re-ranking效果更好
5. **生成优化**：Prompt设计和幻觉控制
6. **持续优化**：建立评估体系，持续迭代

掌握这些内容，RAG相关的面试问题就能轻松应对！
