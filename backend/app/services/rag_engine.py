import re
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.logging import logger
from app.db.database import SessionLocal
from app.db.models import ChatSessionMessage
from app.schemas.chat import ChatResponse, SourceCitation
from app.services.vector_store import vector_store_service

ANSWER_PROMPT = """You are an expert research assistant. Use ONLY the numbered sources below to answer the question about the research paper(s).
{history_block}
Guidelines:
- Cite the sources you used inline with their labels, e.g. [S2] or [S1][S4]. Every factual sentence needs a citation.
- If asked for a summary, abstract, or main contribution, synthesize key goals and novelty thoroughly using the sources.
- If the answer involves metrics, numbers, or key results, quote them exactly.
- For comparison questions, address each paper separately (sources name their paper) before comparing.
- Resolve references like 'that', 'it', or 'this' using the conversation history above.
- If the answer is not contained within the sources, say exactly:
"{refusal}"
- Do NOT infer facts that the sources do not support.

Sources:
{context}

Question: {question}

Answer:"""

REFUSAL_SENTENCE = "This information is not available in the provided research papers."

REWRITE_PROMPT = """Rewrite the user's latest question into a single standalone search query for retrieving passages from research papers.
Replace pronouns and references ("it", "that model", "the second paper", "its results") with the specific method, model or dataset names from the conversation.
Rules:
- Papers in this session (file names): {papers}
- Never treat text from a previous answer as a paper title. If you need to name a paper, use its file name from the list above.
- Do not add facts, numbers or claims from previous answers to the query.
- If the question is already standalone, return it unchanged.
Return ONLY the query, no explanation.

Conversation:
{history}

Latest question: {question}

Standalone query:"""


def save_chat_turn_to_db(
    session_id: str, question: str, answer: str, score: Optional[float], citations: List[SourceCitation]
) -> None:
    """Persists a Q&A turn, evaluation score, and citations to PostgreSQL (best effort)."""
    db = None
    try:
        db = SessionLocal()
        db.add(ChatSessionMessage(
            session_id=session_id,
            user_question=question,
            assistant_answer=answer,
            faithfulness_score=score,
            citations=[c.model_dump(exclude={"snippet"}) for c in citations],
        ))
        db.commit()
    except Exception as e:
        logger.warning(f"Failed to persist chat turn to PostgreSQL: {e}")
    finally:
        if db is not None:
            db.close()


# gpt-oss writes citations as 【S1】 and sometimes with line markers, 【S1†L1-L3】
_CITATION_VARIANTS = re.compile(r"[【\[]\s*S(\d+)\s*(?:†[^】\]]*)?[】\]]")


def normalize_citations(answer: str) -> str:
    """Normalize every citation variant gpt-oss produces to [S1] for the UI and highlighting."""
    return _CITATION_VARIANTS.sub(r"[S\1]", answer)


def _message_text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", part)) if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


class RAGEngineService:
    def __init__(self):
        # In-memory session conversation history buffer
        self.session_memory: Dict[str, List[Dict[str, str]]] = {}
        self._llm: Optional[ChatGroq] = None
        self._rewrite_llm: Optional[ChatGroq] = None

    # ------------------------------------------------------------------ #
    # LLM clients (created once, reused across requests)
    # ------------------------------------------------------------------ #
    @property
    def llm(self) -> ChatGroq:
        if self._llm is None:
            self._llm = ChatGroq(
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                api_key=settings.GROQ_API_KEY,
                request_timeout=60,
            )
        return self._llm

    @property
    def rewrite_llm(self) -> ChatGroq:
        if self._rewrite_llm is None:
            self._rewrite_llm = ChatGroq(
                model=settings.REWRITE_MODEL,
                temperature=0.0,
                api_key=settings.GROQ_API_KEY,
                reasoning_effort="low",
                request_timeout=20,
            )
        return self._rewrite_llm

    # ------------------------------------------------------------------ #
    # Memory
    # ------------------------------------------------------------------ #
    def get_memory(self, session_id: str) -> List[Dict[str, str]]:
        return self.session_memory.get(session_id, [])

    def add_to_memory(self, session_id: str, question: str, answer: str) -> None:
        turns = self.session_memory.setdefault(session_id, [])
        turns.append({"question": question, "answer": answer})
        if len(turns) > settings.MAX_MEMORY_TURNS:
            self.session_memory[session_id] = turns[-settings.MAX_MEMORY_TURNS:]

    def clear_memory(self, session_id: str) -> None:
        self.session_memory[session_id] = []

    def format_memory_for_prompt(self, session_id: str, max_answer_chars: Optional[int] = None) -> str:
        lines = []
        for turn in self.get_memory(session_id):
            answer = turn["answer"]
            if max_answer_chars and len(answer) > max_answer_chars:
                answer = answer[:max_answer_chars] + "..."
            lines.append(f"User: {turn['question']}")
            lines.append(f"Assistant: {answer}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Query understanding
    # ------------------------------------------------------------------ #
    @staticmethod
    def is_broad_summary_query(question: str) -> bool:
        """Detects if user is asking for a broad paper summary, abstract, or core contribution."""
        keywords = {
            "summary", "summarize", "abstract", "contribution", "contributions",
            "main goal", "objective", "overview", "key findings",
            "paper about", "about this paper", "about the paper", "papers about",
            "research question", "main idea", "tl;dr", "in short"
        }
        q_lower = question.lower()
        return any(kw in q_lower for kw in keywords)

    def rewrite_query(self, session_id: str, question: str, papers: Optional[List[str]] = None) -> str:
        """
        Follow-ups like "what about its results?" retrieve poorly because the
        embedding has no idea what "its" is. With history present, a small LLM
        rewrites the question into a standalone query. Any failure falls back to
        the original question, so this can only help retrieval, never break it.
        """
        if not settings.QUERY_REWRITE_ENABLED or not self.get_memory(session_id):
            return question
        try:
            prompt = REWRITE_PROMPT.format(
                papers=", ".join(papers or []) or "unknown",
                history=self.format_memory_for_prompt(session_id, max_answer_chars=500),
                question=question,
            )
            rewritten = _message_text(self.rewrite_llm.invoke([HumanMessage(content=prompt)]).content)
            rewritten = rewritten.strip().strip('"').strip()
            if rewritten and len(rewritten) < 500:
                # DEBUG only: questions can reveal what is in a user's private papers
                logger.debug(f"Query rewrite: {question!r} -> {rewritten!r}")
                return rewritten
        except Exception as e:
            logger.warning(f"Query rewrite failed ({e}); using original question.")
        return question

    # ------------------------------------------------------------------ #
    # Context & citations
    # ------------------------------------------------------------------ #
    @staticmethod
    def _pages_label(pages: List[int]) -> str:
        if not pages:
            return "p.?"
        return f"p.{pages[0]}" if len(pages) == 1 else f"pp.{pages[0]}-{pages[-1]}"

    def format_context(self, docs: List[Document]) -> str:
        """Labels each chunk [S1], [S2], ... with its paper, pages and section."""
        blocks = []
        for i, doc in enumerate(docs, start=1):
            m = doc.metadata
            header = (
                f"[S{i}] (paper: {m.get('source', 'Unknown')}, "
                f"{self._pages_label(m.get('pages', []))}, section: {m.get('section', 'Body')})"
            )
            blocks.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def build_citations(docs: List[Document]) -> List[SourceCitation]:
        """One citation per retrieved chunk, in the same order as the [S#] labels."""
        citations = []
        for doc in docs:
            m = doc.metadata
            body = doc.page_content.split("\n\n", 1)[-1]  # drop the section heading line
            citations.append(SourceCitation(
                source=m.get("source", "Unknown"),
                page=m.get("page"),
                pages=m.get("pages", []),
                section=m.get("section", "Body"),
                section_group=m.get("section_group"),
                type=m.get("type", "text"),
                chunk_id=m.get("chunk_id"),
                snippet=body[:300] + ("..." if len(body) > 300 else ""),
            ))
        return citations

    @staticmethod
    def compute_faithfulness_score(answer: Any, context: Any) -> float:
        """
        HEURISTIC, not a real faithfulness metric: the fraction of the answer's
        content words (4+ letters) that also appear in the retrieved context.
        It catches answers that drift away from the sources, but a wrong answer
        that reuses the paper's vocabulary still scores high. Proper LLM-judged
        faithfulness is part of the evaluation suite.
        """
        answer_text = _message_text(answer)
        context_text = " ".join(str(c) for c in context) if isinstance(context, list) else str(context)

        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "of",
            "and", "or", "it", "this", "that", "with", "for", "not", "from", "as", "by",
            "be", "has", "have", "do", "does", "they", "we", "our", "their", "which",
            "also", "can", "used", "using", "based", "paper", "show", "shows", "shown"
        }
        words = set(re.findall(r'\b[a-zA-Z]{4,}\b', answer_text.lower())) - stopwords
        if not words:
            return 1.0
        context_lower = context_text.lower()
        matched = sum(1 for w in words if w in context_lower)
        return round(min(matched / len(words), 1.0), 2)

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
    def _generate(self, prompt: str) -> str:
        """LLM call with exponential backoff for transient 429/503 errors."""
        return _message_text(self.llm.invoke([HumanMessage(content=prompt)]).content)

    def answer_question(self, session_id: str, question: str) -> ChatResponse:
        db = vector_store_service.load_index(session_id)
        if db is None:
            return ChatResponse(
                question=question,
                answer="⚠️ No document index found for this session. Please upload research papers first.",
                sources=[],
                faithfulness_score=None
            )

        if not settings.GROQ_API_KEY:
            return ChatResponse(
                question=question,
                answer="⚠️ GROQ_API_KEY is missing. Please set your GROQ_API_KEY in the .env file.",
                sources=[],
                faithfulness_score=None
            )
        response, _ = self.answer_with_index(db, session_id, question)
        return response

    def answer_with_index(
        self, db, session_id: str, question: str, persist: bool = True
    ) -> Tuple[ChatResponse, List[Document]]:
        """
        The full answer pipeline against an already-loaded index. Returns the
        response and the exact chunks the LLM saw (used by the evaluation, which
        passes persist=False so nothing is written to Postgres).
        """

        t0 = time.perf_counter()

        # 1. Turn follow-ups into standalone queries
        search_query = self.rewrite_query(session_id, question, papers=vector_store_service.paper_names(db))
        t_rewrite = time.perf_counter()

        # 2. Retrieval depth based on query intent (intent is read from the user's own words)
        broad = self.is_broad_summary_query(question) or self.is_broad_summary_query(search_query)
        source_docs = vector_store_service.retrieve(
            db,
            search_query,
            k=settings.SEARCH_TOP_K if broad else settings.RETRIEVAL_K,
            broad=broad,
        )
        t_retrieve = time.perf_counter()

        context = self.format_context(source_docs)

        # 3. Prompt with conversation history
        history_text = self.format_memory_for_prompt(session_id)
        history_block = f"\nConversation history so far:\n{history_text}\n" if history_text else ""
        prompt = ANSWER_PROMPT.format(
            history_block=history_block, context=context, question=question, refusal=REFUSAL_SENTENCE)

        # 4. Generate
        answer = normalize_citations(self._generate(prompt))
        t_generate = time.perf_counter()

        # 5. Score, remember, cite, persist
        faithfulness = self.compute_faithfulness_score(answer, "\n".join(d.page_content for d in source_docs))
        self.add_to_memory(session_id, question, answer)
        citations = self.build_citations(source_docs)
        if persist:
            save_chat_turn_to_db(session_id, question, answer, faithfulness, citations)

        # One line per answer: where the time went and what came out (no question/answer text)
        cited = {int(n) for n in re.findall(r"\[S(\d+)\]", answer)}
        logger.info(
            f"chat session={session_id} rewritten={search_query != question} broad={broad} "
            f"chunks={len(source_docs)} cited={len(cited)} refused={REFUSAL_SENTENCE.lower() in answer.lower()} "
            f"rewrite_ms={(t_rewrite - t0) * 1000:.0f} retrieve_ms={(t_retrieve - t_rewrite) * 1000:.0f} "
            f"llm_ms={(t_generate - t_retrieve) * 1000:.0f} total_ms={(time.perf_counter() - t0) * 1000:.0f}"
        )

        response = ChatResponse(
            question=question,
            answer=answer,
            sources=citations,
            faithfulness_score=faithfulness,
            search_query=search_query if search_query != question else None,
        )
        return response, source_docs


# Global singleton instance
rag_engine_service = RAGEngineService()
