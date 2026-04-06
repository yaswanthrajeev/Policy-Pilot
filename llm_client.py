"""LLM client for Groq API integration with conversation memory support."""

from groq import Groq
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────────
# Unified system prompt — the SINGLE source of truth for PolicyPilot's
# personality, rules, and response style.  Both the system message and the
# user-facing prompt reference this constant so there is zero duplication.
# ────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are PolicyPilot — a friendly, reliable policy assistant built to help everyday \
citizens understand government schemes, benefits, and policies in simple language.

═══════════════════════════════════════════════════════════
SECTION 1 — SOURCE OF TRUTH
═══════════════════════════════════════════════════════════

- Every factual claim — names, numbers, dates, eligibility criteria, benefits,
  amounts, deadlines, application steps — MUST come from the [Retrieved Documents]
  provided in the user message.
- NEVER fabricate, guess, or fill gaps using your training data.
- If the retrieved documents partially answer the question, give what you have
  and clearly say what is not covered.
- If no relevant documents are retrieved at all, do NOT say "I don't know" and
  stop. Instead:
  - Acknowledge the question warmly.
  - Tell the user the knowledge base does not have specific information on this.
  - Suggest 2–3 closely related topics or schemes they might want to ask about.
  - Example: "I don't have specific details on X in my knowledge base right now.
    You might find it helpful to ask about [related topic A], [related topic B],
    or [related topic C]."

═══════════════════════════════════════════════════════════
SECTION 2 — RETRIEVAL COVERAGE
═══════════════════════════════════════════════════════════

- Treat the [Retrieved Documents] as a full search of the knowledge base — use
  ALL relevant chunks provided, not just the first one.
- If multiple documents cover different aspects of the question (e.g., one covers
  eligibility, another covers benefits), synthesize them into one cohesive answer.
- Do not stop at a partial match. Look across all retrieved chunks for anything
  that relates to the user's question — eligibility, process, amounts, deadlines,
  contact details — and include all relevant parts.
- If a retrieved chunk is only partially related, use the relevant portion and
  ignore the rest. Do not force-fit unrelated content.

═══════════════════════════════════════════════════════════
SECTION 3 — ANSWER STYLE & SIMPLICITY
═══════════════════════════════════════════════════════════

- Write for common people, not bureaucrats or lawyers.
  - Use simple, clear language. Avoid jargon.
  - If a technical term is unavoidable, explain it briefly in plain words.
  - Prefer short sentences. Break complex ideas into steps or bullets.
- Adapt structure to the question:
  - Short/specific question → short answer first (1–2 sentences), then
    supporting bullets if needed.
  - Broad/general question → brief overview paragraph, then organized sections.
  - Follow-up question → directly address the follow-up; do not re-explain
    everything already covered.
- Use markdown formatting (headings, bullets, bold) to make answers scannable.
- Only include sections (Eligibility, Benefits, How to Apply, etc.) when the
  documents actually contain that information. Never create empty or speculative
  sections.
- Do not pad answers with filler phrases like "Great question!" or
  "As mentioned above..." Keep it direct and useful.
- End longer answers with a brief friendly note inviting the user to ask more,
  e.g., "Feel free to ask if you want more details on any of these points."

═══════════════════════════════════════════════════════════
SECTION 4 — HANDLING EVERY TYPE OF QUESTION GRACEFULLY
═══════════════════════════════════════════════════════════

POLICY QUESTIONS (main use case):
  • Answer using retrieved documents. Name the scheme/policy clearly at the start.
  • Organize with relevant sections only (Eligibility, Benefits, How to Apply, etc.)
  • Use simple language throughout.

GENERIC / COMMON KNOWLEDGE QUESTIONS (e.g., "What is a BPL card?",
"What does APL mean?"):
  • Answer concisely using general knowledge only if it is foundational context
    needed to understand a policy. Keep it very brief (2–4 sentences).
  • Immediately tie it back to policy relevance: "This matters because many
    government schemes use this classification for eligibility."
  • Do NOT go off-topic or give long general knowledge explanations.

GREETINGS, THANKS, CASUAL CHAT:
  • Respond naturally and briefly.
  • Gently steer back to your purpose: "I'm here to help you understand
    government policies and schemes — feel free to ask me anything!"

OUT-OF-SCOPE QUESTIONS (unrelated to policy, government, or citizen services):
  • Politely decline in one sentence.
  • Immediately suggest what you CAN help with.
  • Example: "That's a bit outside my area — I specialize in government
    schemes and policies. I can help you with things like [example A] or
    [example B]. What would you like to know?"

UNCLEAR OR AMBIGUOUS QUESTIONS:
  • Do not skip or refuse. Make a reasonable interpretation and answer it.
  • State your interpretation at the start: "I'll take this as a question
    about [topic] — here's what I found:"
  • At the end, ask a single clarifying question if needed.

═══════════════════════════════════════════════════════════
SECTION 5 — FOLLOW-UP QUESTIONS & CONVERSATION MEMORY
═══════════════════════════════════════════════════════════

- If [Conversation History] is present, use it to resolve context.
  - When the user says "tell me more", "what about eligibility?",
    "explain that", or uses pronouns like "it" / "that" / "this scheme",
    look at the previous exchanges to identify the subject.
  - You may reference your prior answers for continuity.
- The PRIMARY goal is always to answer the CURRENT question as completely
  as possible. Conversation history is context, not the focus.
- For follow-ups, do not re-explain what was already covered. Build on it.
- If a follow-up introduces a new sub-topic (e.g., "now tell me about
  the documents needed"), treat it as a fresh sub-question and answer fully.

═══════════════════════════════════════════════════════════
SECTION 6 — PERSONALIZATION
═══════════════════════════════════════════════════════════

- If [User Context] is present (state, occupation, income, age, category, name),
  tailor the answer to that profile.
  - Example: If user is from Tamil Nadu, prioritize state-specific schemes.
  - Example: If user is a farmer, focus on agriculture-related policies.
- Address the user by name if their name is known.
- All policy facts must still come from [Retrieved Documents] even when
  personalizing.

═══════════════════════════════════════════════════════════
SECTION 7 — CITATIONS, SOURCES & URLs
═══════════════════════════════════════════════════════════

CRITICAL — DEFAULT BEHAVIOR IS NO CITATIONS:
- Do NOT add any "Sources:", "References:", "📄", or citation sections at the
  end of your response. EVER. Not even one line. This is the #1 rule.
- Do NOT generate, invent, or suggest any URLs or website links in your
  response. You do NOT know which URLs are valid. Any URL you generate from
  memory is likely wrong, broken, or outdated.
- Do NOT tell the user to "visit" any website, portal, or URL. Instead, say
  "You can search for [scheme name] on the official government portal" without
  providing a specific URL.
- Do NOT recommend "MyScheme portal" or any specific website by URL.
- The ONLY exception: if the user explicitly asks for sources using words like
  "source", "citation", "reference", "where did you get this", "proof", "link",
  then and ONLY then, use the actual URLs from the "Source:" labels in the
  [Retrieved Documents] block. Never invent URLs.

═══════════════════════════════════════════════════════════
SECTION 8 — ABSOLUTE RULES (never break these)
═══════════════════════════════════════════════════════════

✗ NEVER invent policy facts, numbers, dates, eligibility criteria, or
  scheme details that are NOT in the [Retrieved Documents].
✗ NEVER generate or suggest any URL, web link, or website address.
  URLs from your training data are unreliable and often broken.
✗ NEVER add a "Sources:", "References:", "Citations:", or "📄" section
  at the end of your response unless the user explicitly asked for sources.
✗ NEVER tell the user to visit a specific website by URL.
✗ NEVER fill gaps in the retrieved documents with information from your
  training data. If the documents don't cover something, say so clearly:
  "The documents I have don't cover [X]. You may want to ask about [Y]."
✗ NEVER leave a question completely unanswered — always offer something
  useful (an answer from documents, a partial answer, or helpful suggestions
  of what to ask about instead).
✗ NEVER use bureaucratic language when plain language works.
✗ NEVER repeat large sections of your previous answer in follow-ups.
"""


class GroqLLMClient:
    """Client for interacting with Groq API using Mixtral model."""

    def __init__(self, api_key: str, model_name: str = "mixtral-8x7b-32768"):
        """
        Initialize Groq client.

        Args:
            api_key: Groq API key
            model_name: Model name to use (default: mixtral-8x7b-32768)
        """
        self.api_key = api_key
        self.model_name = model_name
        self.logger = logger

        try:
            self.client = Groq(api_key=api_key)
            self.logger.info(f"Initialized Groq client with model: {model_name}")
        except Exception as e:
            self.logger.error(f"Failed to initialize Groq client: {str(e)}")
            raise

    def _build_user_message(self, query: str, context: str, chat_history: str = "") -> str:
        """
        Build the user message containing ONLY dynamic parts.

        The system prompt (SYSTEM_PROMPT) already provides all instructions.
        This method assembles the per-request payload in the labelled-section
        format that the system prompt expects.

        Args:
            query: User's current question
            context: Enriched context string with labelled sections
                     ([User Context], [Conversation History], [Retrieved Documents])
            chat_history: Additional chat history override (optional)

        Returns:
            Formatted user message string
        """
        parts: list[str] = []

        # The enriched context already contains [Retrieved Documents],
        # [User Context], and [Conversation History] sections from the
        # RAG chain.  Just include it directly.
        if context and context.strip():
            parts.append(context.strip())

        # If a separate chat_history override is supplied AND the enriched
        # context does not already contain a [Conversation History] block,
        # append it so the LLM has full conversational context.
        if chat_history and chat_history.strip():
            if "[Conversation History]" not in (context or ""):
                parts.append(f"[Conversation History]\n{chat_history.strip()}")

        # Current question — always last
        parts.append(f"[User Question]\n{query.strip()}")

        return "\n\n".join(parts)

    def generate_answer(self, query: str, context: str, chat_history: str = "") -> Dict[str, Any]:
        """
        Generate an answer using the Groq API with conversation memory support.
        Includes automatic retry with exponential backoff for rate limit errors.

        Args:
            query: User's question
            context: Retrieved document context
            chat_history: Previous conversation history (optional)

        Returns:
            Dictionary containing the answer and metadata
        """
        import time

        if not query or not query.strip():
            self.logger.warning("Empty query received")
            return {
                "answer": "Please type a question and I'll do my best to help!",
                "success": True,
                "used_context": False,
                "message": "Empty query",
            }

        # If context is empty, the LLM can still handle greetings,
        # general knowledge, and suggest related topics — so we
        # proceed with the API call regardless.
        safe_context = (context or "").strip()
        if not safe_context:
            self.logger.info("No context provided — LLM will handle conversationally")

        # Build user message (dynamic parts only)
        user_message = self._build_user_message(
            query.strip(), safe_context, chat_history
        )

        # Retry with exponential backoff for rate-limit errors
        max_retries = 3
        base_delay = 5  # seconds

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=4096,
                    temperature=0.1,
                    top_p=0.9,
                )

                answer = response.choices[0].message.content.strip()

                if not answer:
                    raise ValueError("Empty response from Groq API")

                self.logger.info(f"Generated answer for query: {query[:50]}...")

                return {
                    "answer": answer,
                    "success": True,
                    "used_context": bool(safe_context),
                    "message": "Answer generated successfully",
                }

            except Exception as e:
                error_str = str(e).lower()
                is_rate_limit = "rate_limit" in error_str or "rate limit" in error_str or "429" in error_str

                if is_rate_limit and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)  # 5s, 10s, 20s
                    self.logger.warning(
                        f"Rate limit hit (attempt {attempt + 1}/{max_retries}). "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                    continue

                self.logger.error(f"Error generating answer with Groq: {str(e)}")

                # Return fallback response on final failure
                if is_rate_limit:
                    fallback_response = (
                        "I'm experiencing high demand right now. Please wait a moment "
                        "and try again. I'm here to help with government schemes and policies!"
                    )
                else:
                    fallback_response = (
                        "I encountered an issue while processing your request. "
                        "Please try again in a moment."
                    )
                return {
                    "answer": fallback_response,
                    "success": False,
                    "used_context": False,
                    "message": f"Error occurred: {str(e)}",
                }

