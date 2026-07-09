from langchain_core.documents import Document
import os

doc=Document(
        page_content="This is main text content to create RAG",
        metadata={
            "source":"local",
            "pages":1,
            "author":"Indra",
            "date_created":"2026-06-27"
        }
    )

# print(doc)

os.makedirs("data/text",exist_ok=True)
with open("data/text/raw.txt", "w") as f:
    f.write(doc.page_content)

sample_texts={
    "data/text/machineLearning.txt":"it is a subset of AI that deals with the development of algorithms that allow computers to learn from data and make predictions or decisions",
    "data/text/IndianPolitics.txt":"it is a subtopic of Social Science, it covers the topics like Indian history,the constitution and the political system of India,",
    "data/text/car.txt":"A car is a wheeled motor vehicle used for transportation. Most definitions of car say that they are designed to run primarily on roads, to have seating for one to eight people, to have four wheels, and to be constructed principally for the purpose of transporting people rather than goods."
}


for filepath,content in sample_texts.items():
    with open(filepath,"w") as f:
        f.write(content)

print("Sample files created at data")