"""
Intent & Entity Extraction Module.

Uses the LLM to extract structured intent and entities from user queries,
enabling smarter retrieval and personalized responses.
"""

import json
import logging
from typing import Dict, Any, Optional
from groq import Groq

logger = logging.getLogger(__name__)


class IntentExtractor:
    """Extracts intent, entities, and key information from user queries using LLM."""
    
    def __init__(self, client: Groq, model_name: str):
        self.client = client
        self.model_name = model_name
        self.logger = logger
    
    # ── Patterns for local (no-API) intent classification ──
    _GREETING_WORDS = frozenset({
        "hi", "hello", "hey", "hii", "helo", "helloo", "hiii", "heya",
        "good morning", "good afternoon", "good evening", "howdy",
        "namaste", "namaskar", "vanakkam",
    })
    _THANKS_WORDS = frozenset({
        "thanks", "thank you", "thankyou", "thx", "ty",
        "appreciate it", "much appreciated",
    })
    _CASUAL_PATTERNS = frozenset({
        "who are you", "what are you", "what can you do",
        "help", "help me", "what is this", "how does this work",
    })

    def _try_local_classify(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Attempt to classify trivial intents locally without an API call.
        Returns None if the query needs LLM-based extraction.
        """
        q = query.strip().lower().rstrip("?!.")

        # Check greetings
        if q in self._GREETING_WORDS or any(q.startswith(g) for g in self._GREETING_WORDS):
            return {
                "intent": "greeting",
                "entities": [],
                "search_query": query,
                "is_followup": False,
                "personal_info": {},
            }

        # Check thanks
        if q in self._THANKS_WORDS or any(q.startswith(t) for t in self._THANKS_WORDS):
            return {
                "intent": "thanks",
                "entities": [],
                "search_query": query,
                "is_followup": False,
                "personal_info": {},
            }

        # Check casual
        if q in self._CASUAL_PATTERNS or any(q.startswith(c) for c in self._CASUAL_PATTERNS):
            return {
                "intent": "casual",
                "entities": [],
                "search_query": query,
                "is_followup": False,
                "personal_info": {},
            }

        return None

    def extract(self, query: str, conversation_history: str = "",
                last_exchange: dict = None) -> Dict[str, Any]:
        """
        Extract intent and entities from a user query.
        
        Uses a fast local classifier for obvious intents (greetings, thanks,
        casual) to avoid burning API calls. Falls back to LLM for complex
        queries that need entity/follow-up resolution.
        
        Args:
            query: The user's current question
            conversation_history: Formatted recent conversation context
            last_exchange: Dict with "question" and "answer" of the most
                           recent Q&A pair (used for follow-up resolution)
            
        Returns:
            Dictionary with intent, entities, search_query, is_followup, personal_info
        """
        import time

        # Fast path: classify trivial intents locally (no API call needed)
        local_result = self._try_local_classify(query)
        if local_result is not None:
            self.logger.info(f"Local intent classification: {local_result['intent']}")
            return local_result

        # Slow path: use LLM for complex queries
        max_retries = 2
        base_delay = 5

        for attempt in range(max_retries):
            try:
                prompt = self._build_extraction_prompt(query, conversation_history, last_exchange)
                
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an intent and entity extraction engine. "
                                "You output ONLY valid JSON. No explanations, no markdown."
                            )
                        },
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=512,
                    temperature=0.0,
                    top_p=0.9
                )
                
                raw = response.choices[0].message.content.strip()
                # Clean markdown fences if present
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[-1]
                    if raw.endswith("```"):
                        raw = raw[:-3]
                    raw = raw.strip()
                
                result = json.loads(raw)
                self.logger.info(f"Extracted intent: {result.get('intent', 'unknown')}")
                return result

            except Exception as e:
                error_str = str(e).lower()
                is_rate_limit = "rate_limit" in error_str or "rate limit" in error_str or "429" in error_str

                if is_rate_limit and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    self.logger.warning(
                        f"Intent extraction rate limited (attempt {attempt + 1}). "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                    continue

                self.logger.warning(f"Intent extraction failed, using defaults: {e}")
                return {
                    "intent": "question",
                    "entities": [],
                    "search_query": query,
                    "is_followup": bool(conversation_history),
                    "personal_info": {}
                }
    
    def _build_extraction_prompt(self, query: str, history: str,
                                  last_exchange: dict = None) -> str:
        """Build the extraction prompt with follow-up resolution context."""
        prompt = """Analyze the following user query and extract structured information.
Your MOST IMPORTANT job is to produce a good "search_query" — a self-contained
search string that can be used to find relevant documents in a vector database.

"""
        # Give the extractor the last Q&A pair explicitly so it can resolve
        # vague follow-ups like "tell me more", "what about eligibility?", etc.
        if last_exchange:
            prompt += "=== LAST Q&A EXCHANGE ===\n"
            prompt += f"User asked: {last_exchange.get('question', '')}\n"
            # Truncate long answers to keep prompt reasonable
            prev_answer = last_exchange.get("answer", "")
            if len(prev_answer) > 500:
                prev_answer = prev_answer[:500] + "…"
            prompt += f"Assistant answered: {prev_answer}\n\n"
        
        if history and not last_exchange:
            prompt += f"Recent conversation:\n{history}\n\n"
        
        prompt += f"""Current query: "{query}"

Return a JSON object with exactly these fields:
{{
  "intent": "question" | "followup" | "greeting" | "clarification" | "personal_update" | "thanks" | "casual" | "out_of_scope",
  "entities": ["list of key entities mentioned"],
  "search_query": "<CRITICAL: If the current query is vague or a follow-up (e.g. 'tell me more', 'what about eligibility?', 'explain that'), you MUST rewrite it into a fully self-contained search query by combining it with the topic from the LAST Q&A EXCHANGE above. Never return a vague search_query.>",
  "is_followup": true/false,
  "personal_info": {{}}
}}

INTENT CLASSIFICATION RULES:
- "greeting": greetings like hi, hello, hey, good morning, etc.
- "thanks": thank you, thanks, appreciate it, etc.
- "casual": who are you, help me, what can you do, conversational chitchat
- "out_of_scope": questions clearly unrelated to government/policy (e.g. "what is 2+2", "tell me a joke")
- "followup": follow-up to a previous question (tell me more, what about X, explain that, etc.)
- "clarification": user is clarifying their previous question
- "personal_update": user is sharing personal info (name, state, occupation, etc.)
- "question": any policy, scheme, or government-related question

For personal_info, extract any user details mentioned like name, state, occupation, income, age, category.
Only include fields that are explicitly stated.

Output ONLY the JSON object, nothing else."""
        
        return prompt
    
    def extract_personal_info(self, query: str) -> Dict[str, str]:
        """
        Extract personal information from a user's message.
        Used to auto-populate user memory from conversation.
        
        Args:
            query: User's message
            
        Returns:
            Dictionary of personal info fields found
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract personal information from the user message. "
                            "Return ONLY a JSON object. Empty {} if nothing found."
                        )
                    },
                    {
                        "role": "user",
                        "content": (
                            f'Message: "{query}"\n\n'
                            "Extract any of: name, state, occupation, income, age, category.\n"
                            "Return ONLY JSON like: {\"name\": \"...\", \"state\": \"...\"}\n"
                            "Only include fields explicitly mentioned. Empty {} if none."
                        )
                    }
                ],
                max_tokens=256,
                temperature=0.0
            )
            
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1]
                if raw.endswith("```"):
                    raw = raw[:-3]
                raw = raw.strip()
            
            return json.loads(raw)
        except Exception as e:
            self.logger.debug(f"No personal info extracted: {e}")
            return {}
