"""LLM chains used by the writer and editor agents (local Ollama)."""
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

SYSTEM = """You are an academic research writer.
Write in formal, plain academic English.
Use only the supplied research material. Never invent facts, numbers, authors or references.
Output plain text only. Never use asterisks, hash signs, underscores, bullet points, emojis or decorative symbols.
Cite sources as [1], [2] using the numbers shown in the material."""

PARAGRAPH_HUMAN = """Topic: {topic}
Section: {heading}
Paragraph focus: {instruction}

Key facts:
{facts}

Research material:
{context}

Write ONE academic paragraph of about {words} words (7 to 10 full sentences).
Start directly with the paragraph. No heading, no list, no introduction such as "Here is".
Use specific details from the material and cite them as [n]. If the material is thin, say the evidence is limited."""

TITLE_HUMAN = "Write one formal academic report title, at most 14 words, for this topic: {topic}. Output only the title."


def build_paragraph_chain(model: str = "llama3.2:1b"):
    llm = ChatOllama(model=model, temperature=0.3, num_predict=300, num_ctx=2560, keep_alive="30m")
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", PARAGRAPH_HUMAN)])
    return prompt | llm | StrOutputParser()


def build_title_chain(model: str = "llama3.2:1b"):
    llm = ChatOllama(model=model, temperature=0.2, num_predict=40, num_ctx=1024, keep_alive="30m")
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", TITLE_HUMAN)])
    return prompt | llm | StrOutputParser()
