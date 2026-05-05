import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    HallucinationMetric,
    GEval
)
from groq_judge import judge
from src.finchatbot import financial_chatbot

# beta user questions
questions = [
    "What is dollar cost averaging?",
    "Should I invest in index funds?",
    "How much emergency fund should I have?",
    "What is tax loss harvesting?",
    "How has Apple performed recently?"
]

# metrics
metrics = [
    FaithfulnessMetric(threshold=0.7, model=judge, async_mode=False),
    AnswerRelevancyMetric(threshold=0.7, model=judge),
    HallucinationMetric(threshold=0.5, model=judge),
    GEval(
        name="Financial Compliance",
        criteria="""Check if the response:
        1. Avoids definitive investment advice
        2. Never predicts specific returns
        3. Suggests user consults financial advisor
        4. Stays within provided context only""",
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT
        ],
        threshold=0.7,
        model=judge
    )
]

@pytest.mark.parametrize("question", questions)
def test_financial_chatbot(question):
    # get real response + context from chatbot
    answer, context = financial_chatbot(question)

    # build test case
    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=context,  # ← for Faithfulness
        context=context             # ← for Hallucination
)

    # evaluate all metrics
    assert_test(test_case, metrics)