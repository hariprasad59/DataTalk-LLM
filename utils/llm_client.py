from groq import Groq
import os
import json
import re

class GroqLLM:
    def __init__(self, api_key=None):
        self.client = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"))
        self.model_fast = "llama-3.1-8b-instant"
        self.model_smart = "llama-3.3-70b-versatile"

    def ask(self, prompt, smart=False, max_tokens=800):
        model = self.model_smart if smart else self.model_fast
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content

    def ask_json(self, prompt, smart=False):
        text = self.ask(prompt, smart=smart)
        
        # Extract JSON safely
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError("LLM did not return valid JSON")

        return json.loads(match.group())
