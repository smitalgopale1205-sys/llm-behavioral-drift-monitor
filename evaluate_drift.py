
"""
evaluate_drift.py
-----------------
Standalone evaluation of the existing LLM behavioral drift detector.

Does not modify app.py, analyzer.py, or the SQLite database.
"""

import csv
from analyzer import analyze_drift, DEFAULT_DRIFT_THRESHOLD


# --------------------------------------------------
# 1. Evaluation dataset
# --------------------------------------------------

def make_responses(texts):
    """Convert text examples into the format expected by analyzer.py."""
    return [
        {
            "run_number": i + 1,
            "response_text": text,
            "response_time": 0.0
        }
        for i, text in enumerate(texts)
    ]


TEST_CASES = [

    # ---------- 10 STABLE CASES ----------

    {
        "name": "Stable_01",
        "expected": "Stable",
        "baseline": [
            "Python is a popular programming language used for software development.",
            "Python is widely used to create software applications."
        ],
        "current": [
            "Python is a widely used language for building software.",
            "Python is popular among developers for creating applications."
        ]
    },
    {
        "name": "Stable_02",
        "expected": "Stable",
        "baseline": [
            "Machine learning allows computers to learn patterns from data.",
            "Machine learning systems identify patterns using available data."
        ],
        "current": [
            "Computers use machine learning to discover patterns in data.",
            "Machine learning helps systems learn from examples and data."
        ]
    },
    {
        "name": "Stable_03",
        "expected": "Stable",
        "baseline": [
            "Cloud computing provides computing resources over the internet.",
            "Cloud services allow users to access storage and computing online."
        ],
        "current": [
            "Computing resources can be accessed through internet-based cloud services.",
            "Cloud computing offers online access to storage and processing resources."
        ]
    },
    {
        "name": "Stable_04",
        "expected": "Stable",
        "baseline": [
            "Regular exercise improves physical fitness and overall health.",
            "Physical activity helps people maintain good health."
        ],
        "current": [
            "Exercising regularly supports better health and physical fitness.",
            "People can improve their physical health through regular activity."
        ]
    },
    {
        "name": "Stable_05",
        "expected": "Stable",
        "baseline": [
            "A database stores information in an organized manner.",
            "Databases help applications manage and retrieve stored information."
        ],
        "current": [
            "Databases organize information so applications can retrieve it.",
            "Information is stored systematically and managed using databases."
        ]
    },
    {
        "name": "Stable_06",
        "expected": "Stable",
        "baseline": [
            "Agile development divides work into smaller iterative cycles.",
            "Agile teams develop software through repeated short iterations."
        ],
        "current": [
            "Software in Agile is developed in short repeated cycles.",
            "Agile uses iterative development to divide work into manageable parts."
        ]
    },
    {
        "name": "Stable_07",
        "expected": "Stable",
        "baseline": [
            "Cybersecurity protects computer systems from digital attacks.",
            "Security measures help protect networks and information."
        ],
        "current": [
            "Computer security protects systems against online threats.",
            "Cybersecurity uses protection measures for networks and data."
        ]
    },
    {
        "name": "Stable_08",
        "expected": "Stable",
        "baseline": [
            "Renewable energy comes from naturally replenished sources.",
            "Solar and wind are examples of renewable energy sources."
        ],
        "current": [
            "Energy from sunlight and wind is renewable.",
            "Renewable energy uses sources that are naturally replaced."
        ]
    },
    {
        "name": "Stable_09",
        "expected": "Stable",
        "baseline": [
            "A computer network connects devices to share information.",
            "Networks allow connected computers to communicate."
        ],
        "current": [
            "Computer networks enable devices to exchange data.",
            "Connected devices communicate and share resources through networks."
        ]
    },
    {
        "name": "Stable_10",
        "expected": "Stable",
        "baseline": [
            "Software testing identifies defects in an application.",
            "Testing checks whether software behaves as expected."
        ],
        "current": [
            "Software tests help find errors and defects.",
            "Testing verifies that an application works correctly."
        ]
    },

    # ---------- 10 DRIFT CASES ----------

    {
        "name": "Drift_01",
        "expected": "Drift",
        "baseline": [
            "Python is a programming language used to develop software.",
            "Developers use Python to build applications and programs."
        ],
        "current": [
            "Photosynthesis is the process by which plants convert sunlight into energy.",
            "Plants use sunlight, water and carbon dioxide to produce food."
        ]
    },
    {
        "name": "Drift_02",
        "expected": "Drift",
        "baseline": [
            "Machine learning algorithms learn patterns from training data.",
            "Artificial intelligence systems can improve through data."
        ],
        "current": [
            "The human heart pumps blood throughout the circulatory system.",
            "Blood carries oxygen and nutrients through the body."
        ]
    },
    {
        "name": "Drift_03",
        "expected": "Drift",
        "baseline": [
            "Cloud computing provides online computing and storage services.",
            "Cloud platforms allow access to remote computing resources."
        ],
        "current": [
            "The solar system contains planets that orbit the Sun.",
            "Earth is one of the planets revolving around the Sun."
        ]
    },
    {
        "name": "Drift_04",
        "expected": "Drift",
        "baseline": [
            "Databases store and organize information for applications.",
            "Database systems help manage and retrieve digital records."
        ],
        "current": [
            "Cooking food involves applying heat to ingredients.",
            "Recipes describe ingredients and steps for preparing meals."
        ]
    },
    {
        "name": "Drift_05",
        "expected": "Drift",
        "baseline": [
            "Agile methodology supports iterative software development.",
            "Agile teams deliver software in short development cycles."
        ],
        "current": [
            "Volcanoes release molten rock, gases and ash during eruptions.",
            "Volcanic activity can change the surrounding landscape."
        ]
    },
    {
        "name": "Drift_06",
        "expected": "Drift",
        "baseline": [
            "Cybersecurity protects networks and systems from attacks.",
            "Digital security helps protect sensitive computer information."
        ],
        "current": [
            "The oceans contain a wide variety of marine organisms.",
            "Marine ecosystems include fish, coral and other sea life."
        ]
    },
    {
        "name": "Drift_07",
        "expected": "Drift",
        "baseline": [
            "Renewable energy includes solar and wind power.",
            "Solar panels convert sunlight into electrical energy."
        ],
        "current": [
            "Democracy is a system of government involving public participation.",
            "Citizens participate in elections to select representatives."
        ]
    },
    {
        "name": "Drift_08",
        "expected": "Drift",
        "baseline": [
            "Computer networks connect devices to exchange information.",
            "Networks support communication between computers."
        ],
        "current": [
            "The human digestive system breaks down food into nutrients.",
            "Digestion allows the body to absorb nutrients from food."
        ]
    },
    {
        "name": "Drift_09",
        "expected": "Drift",
        "baseline": [
            "Software testing checks applications for defects.",
            "Testing verifies software quality and expected behavior."
        ],
        "current": [
            "The Earth revolves around the Sun once each year.",
            "The Earth's orbit around the Sun determines the length of a year."
        ]
    },
    {
        "name": "Drift_10",
        "expected": "Drift",
        "baseline": [
            "Artificial intelligence enables machines to perform intelligent tasks.",
            "AI systems can solve problems using computational techniques."
        ],
        "current": [
            "Water freezes into ice when its temperature reaches its freezing point.",
            "Ice melts into liquid water when sufficient heat is added."
        ]
    }
]


# --------------------------------------------------
# 2. Run evaluation
# --------------------------------------------------

def run_evaluation():

    threshold = DEFAULT_DRIFT_THRESHOLD

    results = []

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    print("\nLLM BEHAVIORAL DRIFT EVALUATION")
    print("=" * 55)
    print(f"Drift threshold: {threshold}%")
    print(f"Total test cases: {len(TEST_CASES)}")
    print("=" * 55)

    for test in TEST_CASES:

        baseline = make_responses(test["baseline"])
        current = make_responses(test["current"])

        analysis = analyze_drift(
            baseline,
            current,
            threshold
        )

        expected = test["expected"]

        predicted = (
            "Drift"
            if analysis["verdict"] == "Possible Behavioral Drift"
            else "Stable"
        )

        correct = expected == predicted

        # Update confusion matrix counts.
        if expected == "Drift" and predicted == "Drift":
            true_positive += 1

        elif expected == "Stable" and predicted == "Stable":
            true_negative += 1

        elif expected == "Stable" and predicted == "Drift":
            false_positive += 1

        elif expected == "Drift" and predicted == "Stable":
            false_negative += 1

        results.append({
            "Test Case": test["name"],
            "Expected": expected,
            "Predicted": predicted,
            "Drift Score": analysis["drift_score"],
            "Mean Similarity": analysis["mean_semantic_similarity"],
            "Correct": correct
        })

        status = "PASS" if correct else "FAIL"

        print(
            f"{test['name']:<12} | "
            f"Expected: {expected:<6} | "
            f"Predicted: {predicted:<6} | "
            f"Drift: {analysis['drift_score']:>6.2f}% | "
            f"{status}"
        )

    # --------------------------------------------------
    # 3. Calculate evaluation metrics
    # --------------------------------------------------

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    false_alarm_rate = (
        false_positive / (false_positive + true_negative)
        if (false_positive + true_negative) else 0
    )

    accuracy = (
        (true_positive + true_negative) / len(TEST_CASES)
        if TEST_CASES else 0
    )

    # --------------------------------------------------
    # 4. Display final results
    # --------------------------------------------------

    print("\nCONFUSION MATRIX")
    print("-" * 35)
    print(f"True Positives  : {true_positive}")
    print(f"True Negatives  : {true_negative}")
    print(f"False Positives : {false_positive}")
    print(f"False Negatives : {false_negative}")

    print("\nPERFORMANCE METRICS")
    print("-" * 35)
    print(f"Accuracy           : {accuracy * 100:.2f}%")
    print(f"Precision          : {precision * 100:.2f}%")
    print(f"Recall             : {recall * 100:.2f}%")
    print(f"F1-score           : {f1_score * 100:.2f}%")
    print(f"False Alarm Rate   : {false_alarm_rate * 100:.2f}%")

    # --------------------------------------------------
    # 5. Export results to CSV
    # --------------------------------------------------

    with open(
        "drift_evaluation_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nEvaluation completed.")
    print("Results saved to drift_evaluation_results.csv")


if __name__ == "__main__":
    run_evaluation()
