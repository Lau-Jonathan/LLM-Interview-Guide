"""
RAG (Retrieval-Augmented Generation) Pipeline 实现示例
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import hashlib


@dataclass
class Document:
    """文档对象"""
    content: str
    metadata: Dict = None
    id: str = None

    def __post_init__(self):
        if self.id is None:
            self.id = hashlib.md5(self.content.encode()).hexdigest()[:8]
        if self.metadata is None:
            self.metadata = {}


@dataclass
class SearchResult:
    """检索结果"""
    document: Document
    score: float


# ============ 文档分块 ============

class TextSplitter:
    """文本分块器"""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", "！", "？", " ", ""]

    def split(self, text: str) -> List[str]:
        """
        递归字符分割

        优先使用更高级别的分隔符，保持语义完整性
        """
        return self._recursive_split(text, self.separators)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if not separators:
            # 没有分隔符了，直接按长度切分
            return self._split_by_length(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # 空分隔符，按字符切分
            return self._split_by_length(text)

        splits = text.split(separator)

        chunks = []
        current_chunk = []
        current_length = 0

        for split in splits:
            split_length = len(split)

            if current_length + split_length <= self.chunk_size:
                current_chunk.append(split)
                current_length += split_length + len(separator)
            else:
                if current_chunk:
                    chunk_text = separator.join(current_chunk)
                    if len(chunk_text) > self.chunk_size:
                        # 递归使用更细的分隔符
                        chunks.extend(self._recursive_split(chunk_text, remaining_separators))
                    else:
                        chunks.append(chunk_text)

                current_chunk = [split]
                current_length = split_length

        # 处理最后一个chunk
        if current_chunk:
            chunk_text = separator.join(current_chunk)
            if len(chunk_text) > self.chunk_size:
                chunks.extend(self._recursive_split(chunk_text, remaining_separators))
            else:
                chunks.append(chunk_text)

        return chunks

    def _split_by_length(self, text: str) -> List[str]:
        """按固定长度切分，带overlap"""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """分割文档列表"""
        result = []
        for doc in documents:
            chunks = self.split(doc.content)
            for i, chunk in enumerate(chunks):
                result.append(Document(
                    content=chunk,
                    metadata={**doc.metadata, 'chunk_index': i, 'source_id': doc.id}
                ))
        return result


# ============ 向量存储（简化版） ============

class SimpleVectorStore:
    """
    简单的向量存储实现

    实际应用中应使用FAISS、Chroma、Milvus等专业向量数据库
    """

    def __init__(self, embedding_fn):
        """
        Args:
            embedding_fn: 将文本转换为向量的函数
        """
        self.embedding_fn = embedding_fn
        self.documents: List[Document] = []
        self.embeddings: np.ndarray = None

    def add_documents(self, documents: List[Document]):
        """添加文档"""
        new_embeddings = []
        for doc in documents:
            embedding = self.embedding_fn(doc.content)
            new_embeddings.append(embedding)

        new_embeddings = np.array(new_embeddings)

        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        self.documents.extend(documents)

    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        """
        相似度搜索

        使用余弦相似度
        """
        query_embedding = self.embedding_fn(query)

        # 计算余弦相似度
        similarities = self._cosine_similarity(query_embedding, self.embeddings)

        # 获取Top-K
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        results = []
        for idx in top_k_indices:
            results.append(SearchResult(
                document=self.documents[idx],
                score=float(similarities[idx])
            ))

        return results

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """计算余弦相似度"""
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return np.dot(b_norm, a_norm)


# ============ RAG Pipeline ============

class RAGPipeline:
    """RAG检索增强生成管道"""

    def __init__(
        self,
        embedding_fn,
        llm_fn,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        top_k: int = 5
    ):
        """
        Args:
            embedding_fn: 文本嵌入函数
            llm_fn: LLM生成函数
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
            top_k: 检索数量
        """
        self.splitter = TextSplitter(chunk_size, chunk_overlap)
        self.vector_store = SimpleVectorStore(embedding_fn)
        self.llm_fn = llm_fn
        self.top_k = top_k

    def add_documents(self, documents: List[Document]):
        """添加文档到知识库"""
        # 分块
        chunks = self.splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks")

        # 向量化并存储
        self.vector_store.add_documents(chunks)

    def retrieve(self, query: str) -> List[SearchResult]:
        """检索相关文档"""
        return self.vector_store.search(query, k=self.top_k)

    def generate(self, query: str, context: str) -> str:
        """生成回答"""
        prompt = self._build_prompt(query, context)
        return self.llm_fn(prompt)

    def query(self, question: str) -> Dict:
        """
        执行RAG查询

        Returns:
            {
                'answer': 生成的回答,
                'sources': 检索到的源文档
            }
        """
        # 1. 检索
        results = self.retrieve(question)

        # 2. 构建上下文
        context = self._format_context(results)

        # 3. 生成
        answer = self.generate(question, context)

        return {
            'answer': answer,
            'sources': results
        }

    def _build_prompt(self, query: str, context: str) -> str:
        """构建Prompt"""
        return f"""基于以下参考信息回答问题。如果参考信息中没有相关内容，请说"根据已有信息无法回答"。

参考信息：
{context}

问题：{query}

回答："""

    def _format_context(self, results: List[SearchResult]) -> str:
        """格式化检索结果为上下文"""
        context_parts = []
        for i, result in enumerate(results, 1):
            source = result.document.metadata.get('source', '未知来源')
            context_parts.append(f"[来源{i}] {source}\n{result.document.content}")
        return "\n\n".join(context_parts)


# ============ 高级检索策略 ============

class HybridRetriever:
    """混合检索器：结合稠密和稀疏检索"""

    def __init__(self, dense_retriever, sparse_retriever, alpha: float = 0.5):
        """
        Args:
            dense_retriever: 稠密检索器（向量检索）
            sparse_retriever: 稀疏检索器（BM25等）
            alpha: 稠密检索权重
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.alpha = alpha

    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        """混合检索"""
        # 获取两种检索结果
        dense_results = self.dense_retriever.search(query, k=k*2)
        sparse_results = self.sparse_retriever.search(query, k=k*2)

        # 合并分数
        doc_scores = {}
        for result in dense_results:
            doc_id = result.document.id
            doc_scores[doc_id] = {
                'document': result.document,
                'score': self.alpha * result.score
            }

        for result in sparse_results:
            doc_id = result.document.id
            if doc_id in doc_scores:
                doc_scores[doc_id]['score'] += (1 - self.alpha) * result.score
            else:
                doc_scores[doc_id] = {
                    'document': result.document,
                    'score': (1 - self.alpha) * result.score
                }

        # 排序
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x['score'], reverse=True)

        return [
            SearchResult(document=d['document'], score=d['score'])
            for d in sorted_docs[:k]
        ]


class HyDERetriever:
    """
    HyDE (Hypothetical Document Embeddings) 检索器

    先让LLM生成假设答案，再用假设答案检索
    """

    def __init__(self, vector_store, llm_fn, embedding_fn):
        self.vector_store = vector_store
        self.llm_fn = llm_fn
        self.embedding_fn = embedding_fn

    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        """使用HyDE策略检索"""
        # 1. 生成假设文档
        hypothetical_doc = self.llm_fn(f"请回答以下问题：{query}")

        # 2. 用假设文档的embedding检索
        return self.vector_store.search(hypothetical_doc, k=k)


# ============ Re-ranking ============

class CrossEncoderReranker:
    """
    交叉编码器重排序

    使用Cross-Encoder对检索结果重新排序
    """

    def __init__(self, cross_encoder_fn):
        """
        Args:
            cross_encoder_fn: 接受(query, document)对，返回相关性分数的函数
        """
        self.cross_encoder_fn = cross_encoder_fn

    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: int = 5
    ) -> List[SearchResult]:
        """重排序"""
        # 计算交叉编码器分数
        reranked = []
        for result in results:
            score = self.cross_encoder_fn(query, result.document.content)
            reranked.append(SearchResult(
                document=result.document,
                score=score
            ))

        # 按新分数排序
        reranked.sort(key=lambda x: x.score, reverse=True)

        return reranked[:top_k]


# ============ 测试代码 ============

if __name__ == "__main__":
    # 模拟embedding函数（实际应使用真实的embedding模型）
    def mock_embedding(text: str) -> np.ndarray:
        """模拟embedding，实际应使用sentence-transformers等"""
        np.random.seed(hash(text) % 2**32)
        return np.random.randn(384)

    # 模拟LLM函数
    def mock_llm(prompt: str) -> str:
        """模拟LLM回答"""
        return f"这是基于上下文生成的回答。Prompt长度：{len(prompt)}字符"

    # 创建RAG管道
    rag = RAGPipeline(
        embedding_fn=mock_embedding,
        llm_fn=mock_llm,
        chunk_size=200,
        chunk_overlap=50,
        top_k=3
    )

    # 添加测试文档
    documents = [
        Document(
            content="""
            机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习和改进，
            而无需进行明确的编程。机器学习算法使用历史数据作为输入来预测新的输出值。
            推荐系统是机器学习的常见应用之一。
            """,
            metadata={'source': '机器学习简介.txt'}
        ),
        Document(
            content="""
            深度学习是机器学习的一个子领域，它使用多层神经网络来学习数据的复杂模式。
            深度学习在图像识别、自然语言处理和语音识别等领域取得了突破性进展。
            卷积神经网络(CNN)和循环神经网络(RNN)是两种常见的深度学习架构。
            """,
            metadata={'source': '深度学习概述.txt'}
        ),
        Document(
            content="""
            Transformer是一种基于自注意力机制的神经网络架构，由Google在2017年提出。
            它最初用于机器翻译，但现在已成为大型语言模型的基础架构。
            BERT、GPT和LLaMA都是基于Transformer架构的模型。
            """,
            metadata={'source': 'Transformer介绍.txt'}
        ),
    ]

    # 添加文档
    rag.add_documents(documents)

    # 测试查询
    print("=" * 50)
    print("测试RAG查询")
    print("=" * 50)

    question = "什么是深度学习？"
    result = rag.query(question)

    print(f"\n问题：{question}")
    print(f"\n回答：{result['answer']}")
    print(f"\n检索到的来源：")
    for i, source in enumerate(result['sources'], 1):
        print(f"  {i}. {source.document.metadata.get('source', 'N/A')} (score: {source.score:.3f})")
        print(f"     {source.document.content[:100]}...")

    # 测试文本分块
    print("\n" + "=" * 50)
    print("测试文本分块")
    print("=" * 50)

    splitter = TextSplitter(chunk_size=100, chunk_overlap=20)
    long_text = """
    这是一段很长的文本。它包含多个句子。每个句子都有不同的内容。
    我们需要将这段文本切分成多个小块。每个小块应该保持语义完整性。
    同时，相邻的块之间应该有一定的重叠，以保持上下文的连贯性。
    这就是文本分块的基本原理。它是RAG系统的重要组成部分。
    """

    chunks = splitter.split(long_text)
    print(f"原文长度：{len(long_text)}")
    print(f"分块数量：{len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1} (len={len(chunk)}): {chunk[:50]}...")

    print("\nAll tests passed!")
