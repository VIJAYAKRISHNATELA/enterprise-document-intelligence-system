
import json
from pathlib import Path

files = [
    "reports/batch_1_results.json",
    "reports/batch_2_results.json",
    "reports/batch_3_results.json"
]

for file_path in files:

    print("\n===================================")
    print("FILE:", file_path)
    print("===================================")

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Top-level type:", type(data).__name__)

    if isinstance(data, dict):

        print("Number of top-level entries:", len(data))

        for key, value in list(data.items())[:3]:

            print("\nKey:", key)
            print("Value type:", type(value).__name__)
            print("Value:", repr(value)[:500])

    elif isinstance(data, list):

        print("Number of entries:", len(data))

        for item in data[:3]:
            print(repr(item)[:500])
