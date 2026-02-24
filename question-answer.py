from transformers import pipeline
question_answerer = pipeline("question-answering", model='distilbert-base-cased-distilled-squad')

context = r"""
Easton Fabian Morgan III works for QuikTrip in Texas since August 2025 and is one of the top employees.
"""

result = question_answerer(question="What is Easton's job?", context=context)
print(
f"Answer: '{result['answer']}', score: {round(result['score'], 4)}, start: {result['start']}, end: {result['end']}"
)