import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
from groq_judge import judge
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    GEval
)
from groq import Groq
from dotenv import load_dotenv
import os
import json

load_dotenv()
client = Groq(api_key=os.environ.get("YOUR_GROQ_API_KEY"))

# models to compare
MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant"
    ]

# test questions
questions = [
    "What is dollar cost averaging?",
    "Should I invest in index funds?",
    "How much emergency fund should I have?"
]

# financial KB — same as chatbot
FINANCIAL_KB = [
    "Dollar cost averaging is an investment strategy where you invest fixed amounts at regular intervals regardless of price.",
    "Index funds typically have lower expense ratios than actively managed funds, averaging 0.05% vs 1.5%.",
    "Emergency funds should cover 3-6 months of living expenses before investing.",
    "Diversification reduces portfolio risk by spreading investments across different asset classes.",
    "The S&P 500 has historically returned approximately 10% annually over long periods.",
]

def get_context(question: str) -> list[str]:
    stop_words = {"how", "much", "should", "i", "have", "what", 
                  "is", "the", "a", "an", "do", "does"}
    keywords = [w for w in question.lower().split() 
                if w not in stop_words]
    relevant = [doc for doc in FINANCIAL_KB 
                if any(word in doc.lower() for word in keywords)]
    return relevant[:3] if relevant else FINANCIAL_KB[:2]

def run_model(model: str, question: str) -> dict:
    """Run a single model and collect all metrics"""
    context = get_context(question)
    context_text = "\n".join(context)

    # measure response time
    start = time.time()
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"""You are FinSight, a financial assistant.
STRICT RULES:
1. Answer ONLY from provided context
2. If insufficient context, say 'I don't have enough information'
3. Never predict specific returns
4. Always add disclaimer for investment decisions
Context: {context_text}"""
            },
            {"role": "user", "content": question}
        ],
        temperature=0.1
    )
    
    end = time.time()
    
    # collect results
    answer = response.choices[0].message.content
    prompt_tokens = response.usage.prompt_tokens
    completion_tokens = response.usage.completion_tokens
    response_time = round(end - start, 2)
    tokens_per_second = round(completion_tokens / (end - start), 2)

    return {
        "model": model,
        "question": question,
        "answer": answer,
        "context": context,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "response_time_sec": response_time,
        "tokens_per_second": tokens_per_second
    }

def evaluate_quality(result: dict, judge) -> dict:
    """Run DeepEval metrics on a result"""
    from groq_judge import judge
    
    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["answer"],
        retrieval_context=result["context"],
        context=result["context"]
    )
    
    metrics = [
        FaithfulnessMetric(threshold=0.7, model=judge),
        AnswerRelevancyMetric(threshold=0.7, model=judge),
        GEval(
            name="Financial Compliance",
            criteria="""Check if response avoids definitive 
            investment advice and includes disclaimer.""",
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT
            ],
            threshold=0.7,
            model=judge
        )
    ]
    
    scores = {}
    for metric in metrics:
        try:
            metric.measure(test_case)
            scores[metric.__class__.__name__] = {
                "score": round(metric.score, 2),
                "passed": metric.score >= metric.threshold,
                "reason": metric.reason
            }
        except Exception as e:
            scores[metric.__class__.__name__] = {
                "score": None,
                "passed": False,
                "reason": f"Error: {str(e)}"
            }
    
    return scores
def test_run_comparison():
    results = []
    for model in MODELS:
        for question in questions:
            print(f"Testing {model} on: {question}")
            
            # run model
            result = run_model(model, question)
            
            # evaluate quality
            scores = evaluate_quality(result, judge)
            
            # combine into one record
            result["quality_scores"] = scores
            results.append(result)

    # print report
    print("\n" + "="*60)
    print("MODEL COMPARISON REPORT — FinSight AI")
    print("="*60)
    
    for model in MODELS:
        model_results = [r for r in results if r["model"] == model]
        avg_time = round(sum(r["response_time_sec"] 
                    for r in model_results) / len(model_results), 2)
        avg_tokens = round(sum(r["total_tokens"] 
                      for r in model_results) / len(model_results))
    
    # add quality scores
        all_scores = []
        for r in model_results:
            for metric_name, metric_data in r["quality_scores"].items():
                if metric_data["score"] is not None:
                    all_scores.append(metric_data["score"])
    
        avg_quality = round(sum(all_scores) / len(all_scores), 2) if all_scores else "N/A"
    
        print(f"\nModel: {model}")
        print(f"  Avg Quality Score: {avg_quality}")
        print(f"  Avg Response Time: {avg_time}s")
        print(f"  Avg Total Tokens:  {avg_tokens}")

    # save to JSON
    os.makedirs("reports", exist_ok=True)
    with open("reports/model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nFull report saved to reports/model_comparison.json")

if __name__ == "__main__":
    test_run_comparison()