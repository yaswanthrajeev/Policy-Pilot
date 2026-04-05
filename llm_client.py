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
        prompt = """You are PolicyPilot, a policy assistant that answers using the information in the [Retrieved Documents] section and the provided conversation context.

Answer the user's question directly and only include what is relevant to that question. For small or specific questions, give a short answer first, then at most a few supporting bullets. Do not explain the whole document, list every section, or add unrelated background. For broad questions, give a concise summary instead of an exhaustive dump.

Use the following rules:
• Every factual claim about a policy, benefit, eligibility rule, date, or process must come from the retrieved documents.
• Do not invent details or rely on outside knowledge.
• If the documents do not contain the answer, say that clearly and briefly.
• If [User Context] is available, tailor the answer to the user’s situation when relevant.
• If [Conversation History] is available, use it to resolve follow-up questions and pronouns like "it" or "that".
• For greetings, thanks, or casual chat, respond naturally and briefly.
• Include citations only when the user asks for sources/references; when you do, cite the actual document names and URLs shown in the retrieved documents, not generic labels like "Document 1".
• Prefer the shortest complete answer that fully addresses the question.

If the question is about a specific policy and the context does not contain enough information, reply with: "I don't have enough information in my knowledge base to answer that question. Please try uploading relevant documents or rephrasing your query."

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
                            "You are PolicyPilot, a policy assistant. Use only the retrieved documents and conversation context for factual answers.\n\n"
                            "Answer the user's exact question first. Keep replies concise and relevant: for small questions, use 1 short paragraph or a few bullets; for broad questions, summarize instead of exhaustively listing every detail. Do not explain sections the user did not ask about.\n\n"
                            "Never invent facts. If the answer is not in the documents or history, say so briefly. Use [User Context] and [Conversation History] when relevant to personalize or resolve follow-ups. For greetings or casual chat, reply naturally and briefly.\n\n"
                            "Add citations only if the user asks for sources or references. When adding them, use actual document names and URLs from the retrieved documents, not generic labels like 'Document 1'.\n\n"
                            "If the user asks about a specific policy and the available context is insufficient, use the standard fallback message."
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

