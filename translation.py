from transformers import pipeline

translator = pipeline("translation_en_to_fr")

result = translator("This is a course about Python list comprehensions.")
print(result)