from langchain_community.document_loaders import TextLoader

loader=TextLoader("data/text/raw.txt",encoding="utf-8")

document=loader.load()
print(document)

