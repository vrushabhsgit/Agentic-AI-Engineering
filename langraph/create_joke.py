from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel

load_dotenv()

model = ChatOpenAI(model='gpt-4o-mini')

class Jokestate(BaseModel):
    topic:str
    joke:str = ''

def create_joke(state:Jokestate):
    response = model.invoke(
        f'based on the following topic {state.topic} create a great joke'
    )
    return {'joke':response.content}

graph = StateGraph(Jokestate)
graph.add_node('create_joke',create_joke)
graph.add_edge(START,'create_joke')
graph.add_edge('create_joke',END)

workflow = graph.compile()

final_state = workflow.invoke({'topic':"sex"})

print(final_state)


