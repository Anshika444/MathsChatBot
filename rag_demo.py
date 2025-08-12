import os
os.environ['CURL_CA_BUNDLE']= ''
from dotenv import load_dotenv
 
# Force certificate bundle if needed (fix SSL verification)
# import certifi
# os.environ["SSL_CERT_FILE"] = certifi.where()
 
# Load env
load_dotenv()
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
 
if not all([AZURE_ENDPOINT, AZURE_API_KEY, QDRANT_URL, QDRANT_API_KEY]):
    raise ValueError("Missing required environment variables")
 
# LangChain / Azure imports
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
 
# from langchain_community.llms.azure_openai import AzureOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.vectorstores.qdrant import Qdrant
from qdrant_client import QdrantClient
 
# Initialize Azure embedding and LLM
embeddings = AzureOpenAIEmbeddings(
    model="text-embedding-3-large",  # instead of deployment_name
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version="2024-02-01",  # match your Azure OpenAI version
    chunk_size=512
)
 
llm = AzureChatOpenAI(
    model="gpt-4o-mini",  # or your deployed chat model
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version="2024-02-01",
    temperature=0.2
)
 
# Qdrant client
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
 
# Load and split document
with open("sample.txt", "r", encoding="utf-8") as f:
    content = f.read()
 
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_text(content)
 
# Vector store (creates collection if not exists)
vector_store = Qdrant.from_texts(
    texts=chunks,
    embedding=embeddings,
    client=qdrant_client,
    collection_name="vanilla_rag_demo_azure",
    prefer_grpc=False
)
 
# Retrieval QA chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
)
 
query = "What issues have been reported with the GLC SUV?"
answer = qa.run(query)
 
print("=== Query ===")
print(query)
print("\n=== Answer ===")
print(answer)
 
 