from transformers import pipeline

classifier = pipeline("sentiment-analysis", device=-1)
result = classifier("I love Hugging Face!")
print(result)
better_sentiment = pipeline("sentiment-analysis", device=-1)
result = better_sentiment("I should be more excited to be on the way to LLM mastery!!")
print(result)


question="What are Hugging Face pipelines?"
context="Pipelines are a high level API for inference of LLMs with common tasks"

question_answerer = pipeline("question-answering", device=-1)
result = question_answerer(question=question, context=context)
print(result)
