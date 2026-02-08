from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional
import os
import json

# RAGAS imports
try:
    from ragas import SingleTurnSample, EvaluationDataset
    from ragas.metrics.collections import ResponseRelevancy, Faithfulness, BleuScore, RougeScore, ContextPrecision
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    try:
        # Fallback for older versions
        from ragas import SingleTurnSample, EvaluationDataset
        from ragas.metrics import ResponseRelevancy, Faithfulness, BleuScore, RougeScore, ContextPrecision
        from ragas import evaluate
        RAGAS_AVAILABLE = True
    except ImportError:
        RAGAS_AVAILABLE = False

def evaluate_response_quality(question: str, answer: str, contexts: List[str], reference: Optional[str] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    try:
        # Get OpenAI API key from environment
        api_key = os.getenv('OPENAI_API_KEY', '').strip()
        if not api_key:
            return {"error": "OpenAI API key not found in environment"}

        # Configure LLM and embeddings for RAGAS
        llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo", api_key=api_key))
        embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key))

        # Create evaluation sample
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=reference if reference else ""
        )

        # Create evaluation dataset
        dataset = EvaluationDataset([sample])

        # Define metrics to evaluate
        metrics = [
            ResponseRelevancy(llm=llm),  # Requires LLM
            Faithfulness(llm=llm),       # Requires LLM
        ]

        # Add reference-based metrics if reference is provided
        if reference:
            metrics.extend([
                BleuScore(),
                RougeScore(),
                ContextPrecision()
            ])

        # Run evaluation
        results = evaluate(dataset, metrics=metrics)

        # Extract scores from results
        scores = results.scores[0]  # Get first (and only) sample scores

        # Convert to dictionary with rounded values
        result = {}
        for metric_name, score in scores.items():
            if isinstance(score, (int, float)):
                result[metric_name] = round(float(score), 3)

        return result

    except Exception as e:
        return {"error": f"Evaluation failed: {str(e)}"}


def load_test_questions(file_path: str = "test_questions.json") -> List[Dict]:
    """Load test questions from JSON file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        return questions
    except Exception as e:
        print(f"Error loading test questions: {e}")
        return []


def evaluate_test_dataset(file_path: str = "test_questions.json", rag_client=None) -> Dict[str, List[Dict]]:
    """
    Evaluate the entire test dataset using RAGAS metrics.
    For each question, retrieves context and generates response, then evaluates quality.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}

    try:
        # Get OpenAI API key
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            return {"error": "OpenAI API key not found in environment"}

        # Configure LLM and embeddings
        llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo", api_key=api_key))
        embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key))

        # Load test questions
        test_questions = load_test_questions(file_path)
        if not test_questions:
            return {"error": "No test questions loaded"}

        results = {"evaluations": [], "summary": {}}

        for i, q_data in enumerate(test_questions):
            question = q_data["question"]
            category = q_data.get("category", "general")
            reference = q_data.get("reference", "")

            try:
                # Step 1: Retrieve relevant contexts using RAG
                contexts = []
                if rag_client:
                    # Use actual RAG retrieval
                    from rag_client import retrieve_documents
                    retrieval_result = retrieve_documents(
                        collection=rag_client,
                        query=question,
                        n_results=3  # Get top 3 relevant contexts
                    )
                    if retrieval_result and retrieval_result.get('documents'):
                        contexts = retrieval_result['documents'][0]  # List of retrieved document chunks
                    else:
                        contexts = [f"No relevant context found for: {question[:50]}..."]
                else:
                    # Fallback: use reference as context
                    contexts = [reference] if reference else [f"General context about {question[:50]}..."]

                # Step 2: Generate response using LLM with retrieved contexts
                try:
                    # Format context for LLM
                    context_text = "\n".join(contexts[:3])  # Use top 3 contexts

                    # Generate response using our LLM client
                    from llm_client import generate_response as llm_generate
                    generated_answer = llm_generate(
                        openai_key=api_key,
                        user_message=question,
                        context=context_text,
                        conversation_history=[]
                    )

                    # Handle error responses
                    if generated_answer.startswith("Error:"):
                        generated_answer = f"Generated response failed: {generated_answer}"

                except Exception as e:
                    generated_answer = f"Response generation failed: {str(e)}"
                    contexts = [f"Error context for {question[:50]}..."]

                # Step 3: Evaluate the generated response using RAGAS
                sample = SingleTurnSample(
                    user_input=question,
                    response=generated_answer,
                    retrieved_contexts=contexts,
                    reference=reference
                )

                dataset = EvaluationDataset([sample])
                metrics = [ResponseRelevancy(llm=llm), Faithfulness(llm=llm)]

                if reference:
                    metrics.extend([BleuScore(), RougeScore(), ContextPrecision()])

                eval_results = evaluate(dataset, metrics=metrics)
                scores = eval_results.scores[0]

                # Store per-question results
                evaluation = {
                    "question_id": i + 1,
                    "question": question,
                    "category": category,
                    "generated_answer": generated_answer[:200] + "..." if len(generated_answer) > 200 else generated_answer,
                    "contexts_retrieved": len(contexts),
                    "scores": {k: round(float(v), 3) if isinstance(v, (int, float)) else v
                              for k, v in scores.items()}
                }
                results["evaluations"].append(evaluation)

            except Exception as e:
                results["evaluations"].append({
                    "question_id": i + 1,
                    "question": question,
                    "category": category,
                    "error": str(e)
                })

        # Calculate summary statistics
        if results["evaluations"]:
            valid_scores = [e for e in results["evaluations"] if "scores" in e]
            if valid_scores:
                metrics_summary = {}
                for metric in ["answer_relevancy", "faithfulness", "bleu_score", "rouge_score", "context_precision"]:
                    scores = [e["scores"].get(metric) for e in valid_scores if e["scores"].get(metric) is not None]
                    if scores:
                        metrics_summary[metric] = {
                            "mean": round(sum(scores) / len(scores), 3),
                            "min": min(scores),
                            "max": max(scores)
                        }
                results["summary"] = metrics_summary

        return results

    except Exception as e:
        return {"error": f"Dataset evaluation failed: {str(e)}"}
