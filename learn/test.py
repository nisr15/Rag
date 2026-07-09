# from langchain.document_loaders import TextLoader
import os

# import langchain as d

# # print(dir(d.tools))
# # print(d.__path__)
# # print(d.__doc__)
# # print(d.__file__)
# # print(d.__name__)
# # print(d.__package__)
# # print(d.__version__)

# import pkgutil, langchain

# for loader, module_name, is_pkg in pkgutil.walk_packages(langchain.__path__):
#     print(module_name, "(package)" if is_pkg else "(module)")

# import langchain.agents as agents

# # print(dir(agents))
# print(agents.AgentState)
# help(agents.create_agent)

# from langchain.agents import factory
# print(dir(factory)) 

# from langchain.agents import middleware
# print(dir(middleware)) 

from langchain.agents import structured_output
print(dir(structured_output))