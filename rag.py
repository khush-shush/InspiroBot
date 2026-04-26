import json
import re
import nltk
nltk.download('punkt')

from langchain.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import NLTKTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from rank_bm25 import BM25Okapi
from transformers import pipeline
from sentence_transformers import CrossEncoder


model = OllamaLLM(model="deepseek-r1:7b", temperature=0.7)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")


def clean_text(text):
    text = re.sub(r"Page \d+ of \d+", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def remove_think_tags(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def expand_query(question):
    paraphraser = pipeline("text2text-generation", model="t5-small")
    paraphrases = paraphraser(
        f"Paraphrase: {question}",
        max_length=64,
        num_return_sequences=3,
        do_sample=True
    )
    return [question] + [p["generated_text"] for p in paraphrases]


def dynamic_text_splitter(text):
    splitter = NLTKTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.create_documents([text])


def load_and_clean_corpus(file_path):
    try:
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding="utf-8")  # ✅ Fix: enforce UTF-8

        documents = loader.load()
        return [clean_text(doc.page_content) for doc in documents]
    except Exception as e:
        raise RuntimeError(f"Error loading {file_path}: {e}")


def create_vector_store(corpus_path):
    documents = load_and_clean_corpus(corpus_path)
    text_splitter = NLTKTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.create_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)


def bm25_retrieve(question, corpus):
    tokenized_corpus = [doc.split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(question.split())
    ranked_docs = sorted(zip(corpus, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in ranked_docs[:5]]


def hybrid_retrieval(question, vector_store, corpus, k=5):
    expanded_queries = expand_query(question)
    faiss_docs = []
    for query in expanded_queries:
        faiss_docs.extend(vector_store.similarity_search(query, k=k))

    bm25_docs = [Document(page_content=text) for text in bm25_retrieve(question, corpus)]
    all_docs = list({doc.page_content: doc for doc in faiss_docs + bm25_docs}.values())  # Deduplicate
    ranked_scores = reranker.predict([(question, doc.page_content) for doc in all_docs])
    return [doc for doc, _ in sorted(zip(all_docs, ranked_scores), key=lambda x: x[1], reverse=True)][:k]


def rag_generate(question, corpus_path):
    vector_store = create_vector_store(corpus_path)
    corpus = load_and_clean_corpus(corpus_path)
    relevant_docs = hybrid_retrieval(question, vector_store, corpus)

    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    prompt_template = PromptTemplate(
        template="""
        Use the following context to answer the question.

        Context:
        {context}

        Question: {question}
        """,
        input_variables=["context", "question"]
    )

    chain = prompt_template | model
    llm_response = chain.invoke({"context": context, "question": question})
    return remove_think_tags(llm_response)


if __name__ == "__main__":
    corpus_path = r"plants.pdf"
    question = "What is photosynthesis?"

    generated_answer = rag_generate(question, corpus_path)
    print(generated_answer)
