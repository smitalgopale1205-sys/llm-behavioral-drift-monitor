
import csv
from dotenv import load_dotenv

from llm import get_groq_client, query_model, AVAILABLE_MODELS, LLMError
from analyzer import analyze_drift, DEFAULT_DRIFT_THRESHOLD


# Load API key from the existing .env file.
load_dotenv()

MODEL = AVAILABLE_MODELS[0]
TEMPERATURE = 0.7
RUNS_PER_GROUP = 5

PROMPT = """
Explain what Machine Learning is, how it works,
and give three practical real-world applications.
Use simple English and organize the explanation clearly.
"""


def generate_responses(client, group_name):
    responses = []

    print(f"\nGenerating {group_name} responses...")

    for i in range(RUNS_PER_GROUP):
        print(f"Request {i + 1}/{RUNS_PER_GROUP}...")

        text, response_time = query_model(
            client,
            PROMPT,
            MODEL,
            TEMPERATURE
        )

        responses.append({
            "run_number": i + 1,
            "response_text": text,
            "response_time": response_time
        })

        print(f"Response received in {response_time:.2f} seconds.")

    return responses


def save_responses(baseline, current):
    filename = "real_llm_responses.csv"

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Group",
                "Run",
                "Response",
                "Response Time"
            ]
        )

        writer.writeheader()

        for group, responses in [
            ("Baseline", baseline),
            ("Current", current)
        ]:
            for response in responses:
                writer.writerow({
                    "Group": group,
                    "Run": response["run_number"],
                    "Response": response["response_text"],
                    "Response Time": response["response_time"]
                })

    print(f"\nResponses saved to {filename}")


def main():
    print("\nREAL LLM BEHAVIORAL STABILITY EVALUATION")
    print("=" * 55)
    print(f"Model: {MODEL}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Runs per group: {RUNS_PER_GROUP}")
    print(f"Total API calls: {RUNS_PER_GROUP * 2}")
    print("=" * 55)

    try:
        client = get_groq_client()

        baseline = generate_responses(client, "BASELINE")

        current = generate_responses(client, "CURRENT")

        save_responses(baseline, current)

        result = analyze_drift(
            baseline,
            current,
            DEFAULT_DRIFT_THRESHOLD
        )

        print("\nDRIFT ANALYSIS RESULTS")
        print("-" * 45)

        print(
            f"Mean Semantic Similarity: "
            f"{result['mean_semantic_similarity']:.4f}"
        )

        print(
            f"Drift Score: "
            f"{result['drift_score']:.2f}%"
        )

        print(
            f"Threshold: "
            f"{result['threshold']:.2f}%"
        )

        print(f"Verdict: {result['verdict']}")

        print("\nRESPONSE STATISTICS")
        print("-" * 45)

        print(
            f"Baseline Average Response Time: "
            f"{result['baseline_avg_response_time']:.2f} seconds"
        )

        print(
            f"Current Average Response Time: "
            f"{result['current_avg_response_time']:.2f} seconds"
        )

        print(
            f"Response Time Change: "
            f"{result['response_time_change_percent']:.2f}%"
        )

        print(
            f"Baseline Average Word Count: "
            f"{result['baseline_avg_word_count']}"
        )

        print(
            f"Current Average Word Count: "
            f"{result['current_avg_word_count']}"
        )

        print("\nEvaluation completed successfully.")

    except LLMError as error:
        print(f"\nGroq Error: {error}")

    except Exception as error:
        print(f"\nEvaluation Error: {error}")


if __name__ == "__main__":
    main()
