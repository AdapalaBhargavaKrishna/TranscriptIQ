# Actionable Items , decisions , questions
import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough ,  RunnableLambda

load_dotenv()

def get_llm():
    return ChatMistralAI(model = 'mistral-small-latest' , mistral_api_key = os.getenv('MISTRAL_API_KEY'), temperature = 0.3)

def build_chain(system_prompt : str):
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ('system' , system_prompt),
        ('system' , '{text}')
    ])

    return (RunnablePassthrough() | RunnableLambda(lambda x : {'text' : x}) | prompt | llm | StrOutputParser())

def extract_action_items(transcript : str) -> str:
    chain = build_chain(
        "You are an expert transcript analyst. From the  transcript,"
        "extract all action items. For each provide:\n"
        "- Task description\n"
        "- owner (who is responsible) \n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none found say 'No action items found.'"
    )

    return chain.invoke(transcript)


def extract_key_decisions(transcript : str) -> str:
    chain = build_chain(
        "You are an expert transcript analyst. From the transcript,"
        "extract all key decisions made. Format as a numbered list."
        "If none found say 'No key decisions found.'"
    )

    return chain.invoke(transcript)


def extract_questions(transcript : str) -> str:
    chain = build_chain(
        "From the transcript, extract all unresolved questions"
        "or topics needing follow-up. Format as a numbered list."
        "If none found say 'No open questions found.'"
      )

    return chain.invoke(transcript)

