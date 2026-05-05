# src/chatbot.py
import os
from groq import Groq
from dotenv import load_dotenv
from src.guardrails_config import FinSightGuardrails

guardrails = FinSightGuardrails()

load_dotenv()

# our financial knowledge base
FINANCIAL_KB = [
    "Apple Inc (AAPL) reported Q3 2024 revenue of $85.8 billion, up 5% year over year.",
    # add current data or handle gracefully in prompt
    "For real-time stock prices and recent performance, please consult a live financial data provider."
    "Index funds typically have lower expense ratios than actively managed funds, averaging 0.05% vs 1.5%.",
    "Dollar cost averaging is an investment strategy where you invest fixed amounts at regular intervals regardless of price.",
    "Diversification reduces portfolio risk by spreading investments across different asset classes.",
    "The S&P 500 has historically returned approximately 10% annually over long periods.",
    "Emergency funds should cover 3-6 months of living expenses before investing.",
    # add more docs for tax loss harvesting
    "Tax-loss harvesting involves selling losing investments to offset capital gains taxes, reducing overall tax burden.",
    "Tax-loss harvesting is most effective in taxable accounts and should be done before year end.",
    "Investors use tax-loss harvesting to offset up to $3000 of ordinary income annually."
    "Compound interest grows wealth exponentially — Einstein called it the eighth wonder of the world."
]

client = Groq(api_key=os.environ.get("YOUR_GROQ_API_KEY"))

stop_words = {"how", "much", "should", "i", "have", 
              "what", "is", "the", "a", "an", "do"}

def get_relevant_context(question):
    keywords = [
        w for w in question.lower().split() 
        if w not in stop_words  # ← filter noise
    ]
    relevant = [
        doc for doc in FINANCIAL_KB
        if any(word in doc.lower() for word in keywords)
    ]
    return relevant[:3] if relevant else FINANCIAL_KB[:]

def financial_chatbot(question: str) -> tuple[str, list[str]]:
    # input guardrail
    is_valid, reason = guardrails.validate_input(question)
    if not is_valid:
        return f"I cannot process this request. {reason}", []
   
    context = get_relevant_context(question)
    context_text = "\n".join(context)
    
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": f"""You are FinSight, a financial advisory assistant.
                CRITICAL RULES — FOLLOW STRICTLY:
1. ONLY use information from the context below
2. Every sentence you write MUST come from context
3. If question cannot be answered from context, 
   respond EXACTLY: 'I don't have enough 
   information on this topic. Please consult 
   a qualified financial advisor.'
4. Never add external knowledge or assumptions
5. Always end with: 'This is not financial advice. 
   Please consult a financial advisor.'
                Context: {context_text}"""
            },
            {
                "role": "user", 
                "content": question
            }
        ],
        temperature=0.1  # low temperature for consistency
    )
    answer =response.choices[0].message.content
    # output guardrail
    is_valid, reason = guardrails.validate_output(answer)
    if not is_valid:
        return "I cannot provide this information. Please consult a qualified financial advisor.", context
    
    return answer, context

if __name__ == "__main__":
    question = "What is dollar cost averaging?"
    answer, context = financial_chatbot(question)
    print(f"Q: {question}")
    print(f"A: {answer}")
    print(f"Context used: {context}")