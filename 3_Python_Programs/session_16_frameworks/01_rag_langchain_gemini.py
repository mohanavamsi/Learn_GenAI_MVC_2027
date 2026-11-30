"""
Session 16 - Part 5, Demo 1 - The Session 14 RAG app rebuilt with LangChain (Gemini).

LCEL composes steps with the pipe operator:   retriever | format | prompt | model | parser
Only the chat-model line differs from the OpenAI version.

Run:      python 01_rag_langchain_gemini.py     (2 requests; needs ../session_14_rag_basics/data/docs)
Expected: a cited answer about leave days, then a streamed summary of the travel policy.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import os, pathlib
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from common.config import GEMINI_MODEL, gemini_client

gemini_client()                                 # validates that GEMINI_API_KEY is set
DOCS = pathlib.Path(__file__).resolve().parents[1] / "session_14_rag_basics" / "data" / "docs"

docs = PyPDFDirectoryLoader(str(DOCS)).load()                                             # 1. load
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150).split_documents(docs)   # 2. chunk
store = Chroma.from_documents(chunks, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))      # 3. embed + store
retriever = store.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. Cite [source p.page]. If the answer isn't there, say you don't know."),
    ("human", "<context>{context}</context>\n\nQuestion: {question}"),
])


def format_docs(docs):
    return "\n\n".join(f'[{pathlib.Path(d.metadata["source"]).name} p.{d.metadata.get("page", 0) + 1}]\n{d.page_content}'
                       for d in docs)


# 4. the only provider-specific line: which chat model to use
llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0, google_api_key=os.getenv("GEMINI_API_KEY"))
chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())

print(chain.invoke("How many leave days do employees get?"))
for piece in chain.stream("Summarize the travel policy."):          # streaming comes for free
    print(piece, end="", flush=True)
print()
