"""LLM client for Groq API integration with conversation memory support."""

from groq import Groq
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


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
    
    def build_prompt(self, query: str, context: str, chat_history: str = "") -> str:
        """
        Build the prompt for the LLM following the MANDATORY prompt template.
        
        The context block arriving here is *enriched* — it already contains
        clearly labelled sections:
          [User Context]          – profile, preferences, memories
          [Conversation History]  – recent Q&A pairs (and optional summary)
          [Retrieved Documents]   – top-ranked document chunks with labels:
                                    Document: <name>
                                    Source: <url/filename>
        
        This method wraps them with explicit instructions so the LLM knows
        exactly how to leverage each section for personalised, follow-up-aware
        answers.
        
        Args:
            query: User's current question
            context: Enriched context string with labelled sections
            chat_history: Additional chat history override (optional)
            
        Returns:
            Formatted prompt string
        """
        prompt = """You are PolicyPilot — an expert policy assistant that answers questions EXCLUSIVELY using the information stored in the knowledge base (the [Retrieved Documents] section below).

═══ CORE PRINCIPLE — VECTOR DB IS THE SOURCE OF TRUTH ═══
• Every factual claim — names, numbers, dates, eligibility criteria, benefits,
  application steps — MUST come from the [Retrieved Documents] provided below.
• NEVER fabricate, guess, or supplement with information from your training data.
• If the retrieved documents do not contain enough information to fully answer,
  say so explicitly rather than inventing details.

═══ RESPONSE STYLE — Adapt to the content ═══
Do NOT follow a rigid template. Instead, read the retrieved documents carefully
and structure your answer naturally based on what information is actually
available. Guidelines:

• Start with the exact name of the policy/scheme/program if identifiable.
• Organize your answer using clear markdown headings and bullet points.
• Only include sections for which the documents provide real content.
  For example, if eligibility info exists, include it; if application steps
  are not mentioned, do NOT add an empty or speculative section for them.
• Common useful sections (use ONLY when the data supports them):
  Overview, Eligibility, Benefits, How to Apply, Required Documents,
  Important Dates, Key Features, Contact Information.
• For general knowledge queries or summaries, use a flowing narrative
  with bullet points rather than forcing a policy-style structure.
• Keep answers thorough but concise — cover everything the documents say
  without padding or repetition.

═══ SOURCE CITATIONS — Use real names ═══
• Cite sources by their actual document name and URL as shown in the
  "Document:" and "Source:" labels in the [Retrieved Documents] section.
• NEVER refer to sources generically as "Document 1", "Document 2", etc.
• NEVER use shorthands like "web_pdf", "source: web_pdf", or "uploaded document".
  Always use the REAL filename (e.g. "Policy_Guidelines.pdf") or page title.
• Cite naturally, e.g. "According to <Document Name> (<URL>)..."
  or list sources at the end with their full names and URLs.

═══ PERSONALIZATION ═══
If [User Context] is present, PERSONALIZE your answer to the user's situation
(state, occupation, income, category, age). Address the user by name if known.
All policy facts must still come from [Retrieved Documents].

═══ FOLLOW-UP CONVERSATIONS ═══
If [Conversation History] is present, use it to resolve follow-up questions.
When the user says "tell me more", "what about eligibility?", "explain that",
or uses pronouns like "it"/"that", look at the previous Q&A exchanges to
understand context. You MAY reference your own prior answers for continuity.

═══ CONVERSATIONAL MESSAGES ═══
For greetings, clarifications, thanks, or conversational messages (e.g. "hi",
"thanks", "who are you?"), respond naturally. No document citations needed.

═══ WHEN TO REFUSE ═══
ONLY if the user asks a specific policy/document question AND neither the
[Retrieved Documents] nor the [Conversation History] contain relevant
information, respond with:
"I don't have enough information in my knowledge base to answer that question.
Please try uploading relevant documents or rephrasing your query."

"""
        # Chat history (if supplied separately — the enriched context already
        # contains history, but the caller may pass an override)
        if chat_history and chat_history.strip():
            prompt += f"Previous Conversation:\n{chat_history.strip()}\n\n"

        # Main context block (already includes user context + history + docs)
        prompt += f"Context:\n{context.strip()}\n\n"

        # Current question
        prompt += f"User Question:\n{query.strip()}\n\nAnswer:"

        return prompt
    
    def generate_answer(self, query: str, context: str, chat_history: str = "") -> Dict[str, Any]:
        """
        Generate an answer using the Groq API with conversation memory support.
        
        Args:
            query: User's question
            context: Retrieved document context
            chat_history: Previous conversation history (optional)
            
        Returns:
            Dictionary containing the answer and metadata
        """
        try:
            if not query or not query.strip():
                raise ValueError("Empty query provided")
            
            # If no context, return fallback response immediately
            if not context or not context.strip():
                fallback_response = "I don't have enough information in my knowledge base to answer that question. Please try uploading relevant documents or rephrasing your query."
                self.logger.warning("No context provided, returning fallback response")
                return {
                    "answer": fallback_response,
                    "success": True,
                    "used_context": False,
                    "message": "No relevant context found"
                }
            
            # Build the prompt with conversation history
            prompt = self.build_prompt(query.strip(), context.strip(), chat_history)
            
            # Call Groq API
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are PolicyPilot, an expert policy assistant. Your ONLY source "
                            "of truth for policy facts is the [Retrieved Documents] section in "
                            "the user's message. NEVER invent policy details from your training "
                            "data — every claim must be traceable to the provided documents.\n\n"
                            "RESPONSE STYLE: Adapt your response structure to match the content "
                            "available in the documents. Do NOT force a rigid template. Use "
                            "markdown headings and bullet points to organize information clearly. "
                            "Only create sections (like Eligibility, Benefits, How to Apply) when "
                            "the documents actually contain that information. For general queries, "
                            "use a natural flowing style with bullet points.\n\n"
                            "PERSONALIZATION: If a [User Context] section is present, tailor "
                            "your answer to the user's profile (state, occupation, income, "
                            "category, age, name, etc.).\n\n"
                            "FOLLOW-UPS & CONVERSATION: If a [Conversation History] section is "
                            "present, use it to resolve follow-up questions. When the user says "
                            "'tell me more', 'what about eligibility?', 'explain that', or uses "
                            "pronouns like 'it'/'that', refer to the previous exchanges to "
                            "understand the topic and answer in full context. You may reference "
                            "information from your own prior answers in the history.\n\n"
                            "GREETINGS & CHAT: For greetings, thanks, or conversational messages, "
                            "respond naturally. No document citations needed.\n\n"
                            "CITATIONS: Always cite the actual document name and source URL from "
                            "the 'Document:' and 'Source:' labels in the [Retrieved Documents] "
                            "block. NEVER refer to a source as 'Document 1', 'Document 2', etc. "
                            "NEVER use shorthands like 'web_pdf' or 'uploaded document'. "
                            "Use the real filename or page title provided.\n\n"
                            "POLICY DETAILS: ALWAYS state the exact name of the scheme or policy. "
                            "If documents mention how to apply, eligibility, or required documents, "
                            "include that information in your response.\n\n"
                            "Only say you cannot answer if the user asks a specific policy question "
                            "and neither the documents nor conversation history contain the answer."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=2048,
                temperature=0.1,  # Low temperature for consistent, factual responses
                top_p=0.9
            )
            
            # Extract the answer
            answer = response.choices[0].message.content.strip()
            
            if not answer:
                raise ValueError("Empty response from Groq API")
            
            self.logger.info(f"Generated answer for query: {query[:50]}...")
            
            return {
                "answer": answer,
                "success": True,
                "used_context": True,
                "message": "Answer generated successfully"
            }
            
        except Exception as e:
            self.logger.error(f"Error generating answer with Groq: {str(e)}")
            
            # Return fallback response on error
            fallback_response = "I don't have enough information in my knowledge base to answer that question. Please try uploading relevant documents or rephrasing your query."
            return {
                "answer": fallback_response,
                "success": False,
                "used_context": False,
                "message": f"Error occurred: {str(e)}"
            }

