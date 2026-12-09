from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel

load_dotenv()

llm = ChatOpenAI(model='gpt-4o-mini')

class Recipestate(BaseModel):
    food_item:str
    shopping_list:str=''
    recipe:str=''
    cost:str=''

def make_recipe(state:Recipestate):
    response = llm.invoke(f'i want to eat the {state.food_item} so tell me a recipe for it')
    return {'recipe':response.content}

def order(state:Recipestate):
    response = llm.invoke(f'i want to eat {state.food_item} and this is the recipe {state.recipe} so order the items for this ')
    return {'shopping_list':response.content,'cost':'1234'}

graph = StateGraph(Recipestate)

graph.add_node('make_recipe',make_recipe)
graph.add_node('order',order)

graph.add_edge(START,'make_recipe')
graph.add_edge('make_recipe','order')
graph.add_edge('order',END)

workflow = graph.compile()

png = workflow.get_graph().draw_mermaid_png()
with open('updatime_two_items.png', 'wb') as f:
    f.write(png)

final_state = workflow.invoke({'food_item':"chicken_biryani"})

print(final_state)