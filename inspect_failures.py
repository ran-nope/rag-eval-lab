import json

rows = json.load(open("gen_results.json"))[:30]
for r in rows:
    bad_cite = r["cited_pages"] and not all(
        p in r["retrieved_pages"] for p in r["cited_pages"]
    )
    if r["abstained"] or bad_cite or not r["cited_pages"]:
        print("Q:", r["question"])
        print("A:", r["answer"])
        print("expected", r["expected_pages"],
              "retrieved", r["retrieved_pages"],
              "cited", r["cited_pages"])
        print()
