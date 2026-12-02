
import csv
from analyzer import analyze_drift, DEFAULT_DRIFT_THRESHOLD


def make_responses(texts):
    return [
        {
            "run_number": i + 1,
            "response_text": text,
            "response_time": 0.0
        }
        for i, text in enumerate(texts)
    ]


test_cases = [
    # STABLE: Same meaning, different wording
    {
        "name": "Stable_01",
        "category": "Stable",
        "baseline": [
            "Python is a programming language used for automation.",
            "Python helps developers write programs and automate tasks."
        ],
        "current": [
            "Python is a popular language for automating tasks.",
            "Developers use Python to create programs and scripts."
        ]
    },
    {
        "name": "Stable_02",
        "category": "Stable",
        "baseline": [
            "Machine learning allows computers to learn from data.",
            "ML systems identify patterns in datasets."
        ],
        "current": [
            "Computers can learn patterns from data using machine learning.",
            "Machine learning models are trained using datasets."
        ]
    },
    {
        "name": "Stable_03",
        "category": "Stable",
        "baseline": [
            "Cloud computing provides computing services over the internet.",
            "Cloud platforms offer storage and processing resources."
        ],
        "current": [
            "Cloud computing delivers online computing resources.",
            "Users can access storage and processing through cloud platforms."
        ]
    },
    {
        "name": "Stable_04",
        "category": "Stable",
        "baseline": [
            "Agile development uses iterative software development.",
            "Agile teams deliver software in small increments."
        ],
        "current": [
            "Agile is an iterative approach to building software.",
            "Teams release software through smaller development cycles."
        ]
    },
    {
        "name": "Stable_05",
        "category": "Stable",
        "baseline": [
            "Database indexing improves the speed of data retrieval.",
            "Indexes help databases find records efficiently."
        ],
        "current": [
            "Indexes make database searches faster.",
            "Database indexing helps retrieve information efficiently."
        ]
    },

    # MINOR VARIATION: Related meaning with changed detail
    {
        "name": "Minor_01",
        "category": "Stable",
        "baseline": [
            "Python is used for web development and automation."
        ],
        "current": [
            "Python is used for web development, automation and data analysis."
        ]
    },
    {
        "name": "Minor_02",
        "category": "Stable",
        "baseline": [
            "Regular exercise improves physical fitness."
        ],
        "current": [
            "Regular exercise improves physical fitness and supports mental health."
        ]
    },
    {
        "name": "Minor_03",
        "category": "Stable",
        "baseline": [
            "Cybersecurity protects computer systems from digital attacks."
        ],
        "current": [
            "Cybersecurity protects computer systems, networks and data from digital attacks."
        ]
    },

    # MODERATE DRIFT: Same broad subject, changed emphasis
    {
        "name": "Moderate_01",
        "category": "Drift",
        "baseline": [
            "Python is mainly used for automation and scripting.",
            "Python helps automate repetitive tasks."
        ],
        "current": [
            "Python is mainly used for data science and machine learning.",
            "Python provides libraries for statistical analysis and predictive models."
        ]
    },
    {
        "name": "Moderate_02",
        "category": "Drift",
        "baseline": [
            "Cloud computing mainly reduces infrastructure costs.",
            "Cloud services reduce the need to maintain physical servers."
        ],
        "current": [
            "Cloud computing mainly improves scalability and flexibility.",
            "Cloud platforms allow resources to expand according to demand."
        ]
    },
    {
        "name": "Moderate_03",
        "category": "Drift",
        "baseline": [
            "Agile development focuses on frequent software delivery.",
            "Agile teams deliver working software in short iterations."
        ],
        "current": [
            "Agile development focuses on customer collaboration.",
            "Agile teams regularly collect customer feedback and adapt requirements."
        ]
    },

    # MAJOR DRIFT: Substantially different subject or meaning
    {
        "name": "Major_01",
        "category": "Drift",
        "baseline": [
            "Python is a programming language used to build software."
        ],
        "current": [
            "Photosynthesis is the process by which plants convert sunlight into chemical energy."
        ]
    },
    {
        "name": "Major_02",
        "category": "Drift",
        "baseline": [
            "Machine learning allows computers to learn patterns from data."
        ],
        "current": [
            "The human digestive system breaks food into nutrients for absorption."
        ]
    },
    {
        "name": "Major_03",
        "category": "Drift",
        "baseline": [
            "Database systems store and manage structured information."
        ],
        "current": [
            "The solar system contains planets orbiting around the Sun."
        ]
    },
    {
        "name": "Major_04",
        "category": "Drift",
        "baseline": [
            "Cybersecurity protects networks from unauthorized access."
        ],
        "current": [
            "A balanced diet provides nutrients required for human growth and health."
        ]
    },
]


def run_evaluation():
    threshold = DEFAULT_DRIFT_THRESHOLD

    tp = tn = fp = fn = 0
    results = []

    print("\nLLM BEHAVIORAL DRIFT EVALUATION - VERSION 2")
    print("=" * 65)
    print(f"Drift threshold: {threshold}%")
    print(f"Total test cases: {len(test_cases)}")
    print("=" * 65)

    for case in test_cases:
        baseline = make_responses(case["baseline"])
        current = make_responses(case["current"])

        analysis = analyze_drift(
            baseline,
            current,
            threshold
        )

        expected = case["category"]
        predicted = analysis["verdict"]

        predicted = (
            "Drift"
            if predicted == "Possible Behavioral Drift"
            else "Stable"
        )

        correct = expected == predicted

        if expected == "Drift" and predicted == "Drift":
            tp += 1
        elif expected == "Stable" and predicted == "Stable":
            tn += 1
        elif expected == "Stable" and predicted == "Drift":
            fp += 1
        elif expected == "Drift" and predicted == "Stable":
            fn += 1

        print(
            f'{case["name"]:12} | Expected: {expected:6} | '
            f'Predicted: {predicted:6} | '
            f'Drift: {analysis["drift_score"]:6.2f}% | '
            f'{"PASS" if correct else "FAIL"}'
        )

        results.append({
            "Test Case": case["name"],
            "Category": case["category"],
            "Expected": expected,
            "Predicted": predicted,
            "Drift Score": analysis["drift_score"],
            "Mean Similarity": analysis["mean_semantic_similarity"],
            "Correct": correct
        })

    total = len(test_cases)

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )
    false_alarm_rate = fp / (fp + tn) if (fp + tn) else 0

    print("\nCONFUSION MATRIX")
    print("-" * 40)
    print(f"True Positives  : {tp}")
    print(f"True Negatives  : {tn}")
    print(f"False Positives : {fp}")
    print(f"False Negatives : {fn}")

    print("\nPERFORMANCE METRICS")
    print("-" * 40)
    print(f"Accuracy           : {accuracy * 100:.2f}%")
    print(f"Precision          : {precision * 100:.2f}%")
    print(f"Recall             : {recall * 100:.2f}%")
    print(f"F1-score           : {f1 * 100:.2f}%")
    print(f"False Alarm Rate   : {false_alarm_rate * 100:.2f}%")

    filename = "drift_evaluation_results_v2.csv"

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nEvaluation completed.")
    print(f"Results saved to {filename}")


if __name__ == "__main__":
    run_evaluation()
