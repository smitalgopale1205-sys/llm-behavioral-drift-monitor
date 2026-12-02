
import sqlite3

conn = sqlite3.connect("llm_monitor.db")
cursor = conn.cursor()

print("\n===== DATABASE TABLES =====")

tables = cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
).fetchall()

for table in tables:
    print(table[0])

print("\n===== EXPERIMENTS SCHEMA =====")
for row in cursor.execute("PRAGMA table_info(experiments)"):
    print(tuple(row))

print("\n===== RESPONSES SCHEMA =====")
for row in cursor.execute("PRAGMA table_info(responses)"):
    print(tuple(row))

print("\n===== RECORD COUNTS =====")

print("Experiments:",
      cursor.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])

print("Responses:",
      cursor.execute("SELECT COUNT(*) FROM responses").fetchone()[0])

print("\n===== EXPERIMENT SUMMARIES =====")

for row in cursor.execute("""
    SELECT id, timestamp, prompt_version, model,
           temperature, num_runs, consistency_score,
           avg_word_count, avg_sentence_count,
           avg_response_time, substr(prompt, 1, 60)
    FROM experiments
    ORDER BY id
"""):
    print(row)

conn.close()

print("\nDatabase inspection completed!")
