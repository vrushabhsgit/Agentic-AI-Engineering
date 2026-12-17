from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph,START,END
from pydantic import BaseModel

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")

class GuideState(BaseModel):
    city:str
    food:str=""
    travel_places:str=""
    budget:str=""
    guide:str=""

def find_best_food(state:GuideState):
    response=llm.invoke(f"find the best food in the city {state.city} and only tell me in two lines")
    return {'food':response.content}

def find_best_travel_places(state:GuideState):
    response=llm.invoke(f"find the best travel places in the city {state.city} and only tell me in two lines")
    return {'travel_places':response.content}

def estimate_budget(state:GuideState):
    response=llm.invoke(f"make the best affordable travel budget to travel in the city {state.city} and only tell me in two lines")
    return {'budget':response.content}

def make_guide(state:GuideState):
    guide = (f'Places:\n{state.travel_places}\n\n'
             f'Food:\n{state.food}\n\n'
             f'Budget:\n{state.budget}')
    return {'guide':guide}

graph = StateGraph(GuideState)

graph.add_node("find_best_food",find_best_food)
graph.add_node("find_best_travel_places",find_best_travel_places)
graph.add_node("estimate_budget",estimate_budget)
graph.add_node("make_guide",make_guide)

graph.add_edge(START,"find_best_food")
graph.add_edge(START,"find_best_travel_places")
graph.add_edge(START,"estimate_budget")

graph.add_edge("find_best_food","make_guide")
graph.add_edge("find_best_travel_places","make_guide")
graph.add_edge("estimate_budget","make_guide")

graph.add_edge("make_guide",END)

workflow = graph.compile()

png = workflow.get_graph().draw_mermaid_png()
with open("02_parallel_nodes.png", "wb") as f:
    f.write(png)

print(workflow.invoke({"city": "Amravati"})["guide"])
