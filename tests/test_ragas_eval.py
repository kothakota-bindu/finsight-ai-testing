import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from src.finchatbot import financial_chatbot
from dotenv import load_dotenv
import json
import os

load_dotenv()

def run_ragas_evaluation():
    # load synthetic test cases
    with open("data/synthetic_test_cases.json") as f:
        test_cases = json.load(f)

    # prepare data for RAGAS
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print("Running chatbot on test cases...")

    num_samples = min(3, len(test_cases))
    for tc in test_cases[:num_samples]:
        answer, context = financial_chatbot(tc["input"])
        questions.append(tc["input"])
        answers.append(answer)
        contexts.append([context] if isinstance(context, str) else context)
        ground_truths.append(tc["expected_output"])

    # create RAGAS dataset
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })

    # setup Groq as RAGAS judge
    groq_llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("YOUR_GROQ_API_KEY")
    )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # wrap for RAGAS
    ragas_llm = LangchainLLMWrapper(groq_llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    # run RAGAS evaluation
    print("\nRunning RAGAS evaluation...")

    metrics1 = [
    Faithfulness(llm=ragas_llm),
    AnswerRelevancy(llm=ragas_llm),
    ContextPrecision(),
    ContextRecall()
]
    results = evaluate(
        dataset,
        metrics=metrics1,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        raise_exceptions=False
    )

    # print results
    print("\n" + "="*50)
    print("RAGAS EVALUATION REPORT — FinSight AI")
    print("="*50)
    df = results.to_pandas()
    print(df.columns)

    # save report
    os.makedirs("reports", exist_ok=True)
    df.to_csv("reports/ragas_report.csv", index=False)
    print("\n RAGAS report saved to reports/ragas_report.csv")

    # overall scores
    print("\n Average Scores:")
    print(f"  Faithfulness:      {df['faithfulness'].mean():.2f}")
    print(f"  Answer Relevancy:  {df['answer_relevancy'].mean():.2f}")
    print(f"  Context Precision: {df['context_precision'].mean():.2f}")
    print(f"  Context Recall:    {df['context_recall'].mean():.2f}")

if __name__ == "__main__":
    run_ragas_evaluation()