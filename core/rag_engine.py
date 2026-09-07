import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough , RunnableLambda
from core.vector_store import build_vector_store , load_vector_store , get_retriever

load_dotenv()

def get_llm():
    return ChatMistralAI(model = 'mistral-small-latest' , mistral_api_key = os.getenv('MISTRAL_API_KEY'), temperature = 0.3)

def format_docs(docs):
    return '\n\n'.join([doc.page_content for doc in docs])

def build_rag_chain(transcript : str, chunk_size : int = 500):
    vector_store = build_vector_store(transcript, chunk_size = chunk_size)
    retriever = get_retriever(vector_store , k = 4)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert transcript assistant. Answer the user's question based only on the transcript context provided below. If the answer is not found in the context, say: 'I could not find this information in the transcript.' Always be concise and precise. If quoting someone, mention it clearly. Context from transcript: {context}"),
        ('human' , '{question}'),
    ])

    rag_chain = (
        {
            'context' : retriever | RunnableLambda(format_docs),
            'question' : RunnablePassthrough()
        }

        | prompt | llm | StrOutputParser()
    )

    return rag_chain

def laod_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever()

    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert transcript assistant. Answer the user's question based only on the transcript context provided below. If the answer is not found in the context, say: 'I could not find this information in the transcript.' Always be concise and precise. If quoting someone, mention it clearly. Context from transcript: {context}"),
        ('human' , '{question}'),
    ])

    rag_chain = (
            {
                'context' : retriever | RunnableLambda(format_docs),
                'question' : RunnablePassthrough()
            }
    
            | prompt | llm | StrOutputParser()
        )
    
    return rag_chain

def ask_question(rag_chain , question : str) -> str:
    print('Question : {question}')
    answer = rag_chain.invoke(question)
    print(f'answer : {answer}')
    return answer