import rag


queries = [
    "How many casual leave days do I get per year?",
    "How many casual leaves?",
    "What is the annual casual leave entitlement?",
    "What is the CL entitlement?",
]

for query in queries:
    result = rag.answer(query)
    print("\nQUERY:", query)
    print("ANSWER:", result)
    