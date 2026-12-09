from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel

load_dotenv()

llm = ChatOpenAI(model='gpt-4o-mini')

class Travelstate(BaseModel):
    intrest:str
    destination:str = ''
    itineray:str = ''

def suggest_destination(state:Travelstate):
    response = llm.invoke(f'i have intrest in {state.intrest} suggest a great destination for me')
    return {'destination':response.content}

def plan_itinery(state:Travelstate):
    response = llm.invoke(f'my destination for travel is {state.destination} so make a itinery for me in two or three lines')
    return {'itinery':response.content}

graph = StateGraph(Travelstate)

graph.add_node('suggest_destination',suggest_destination)
graph.add_node('plan_itinery',plan_itinery)

graph.add_edge(START,'suggest_destination')
graph.add_edge('suggest_destination','plan_itinery')
graph.add_edge('plan_itinery',END)

workflow = graph.compile()

png = workflow.get_graph().draw_mermaid_png()
with open('multiple_nodes.png', 'wb') as f:
    f.write(png)

final_state = workflow.invoke({'intrest':"Beutiful people"})

print(final_state)