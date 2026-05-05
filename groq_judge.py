import os
from dotenv import load_dotenv
from groq import Groq
from deepeval.models import DeepEvalBaseLLM

class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        load_dotenv()
        self.client = Groq(api_key=os.environ.get("YOUR_GROQ_API_KEY"))
    def get_model_name(self):
        return "llama-3.3-70b-versatile"
    def load_model(self):
        return self.client
    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model= "llama-3.3-70b-versatile",
            messages = [
                {
                "role": "system",
                "content": "Always respond in valid JSON format only. No extra text."
            },
            {"role": "user", "content": prompt}
            ]
        ) 
        return response.choices[0].message.content
    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)
    pass

judge = GroqJudge()