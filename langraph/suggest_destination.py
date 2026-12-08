from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END

load_dotenv()

llm = ChatOpenAI(model='gpt-4o-mini')

#maintain the state
class TravelState(BaseModel):
    intrest:str
    destination:str = ''

def suggest_destination(state:TravelState):
    response = llm.invoke(
        f'I love {state.intrest}. suggest me one great travel destination for this'
    )
    return {'destination':response.content}

graph = StateGraph(TravelState)
graph.add_node('suggest_destination',suggest_destination)

graph.add_edge(START,'suggest_destination')
graph.add_edge('suggest_destination',END)

workflow = graph.compile()

png = workflow.get_graph().draw_mermaid_png()
with open('1_suggest_destination.png', 'wb') as f:
    f.write(png)


final_state = workflow.invoke({'intrest':"Beutiful girls"})
print(final_state)