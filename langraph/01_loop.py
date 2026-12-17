from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")

max_retries = 3


class BudgetModel(BaseModel):
    total_cost: int = Field(description="The total cost of the trip")
    feedback: str = Field(
        description="The three lines feedback of how you can make this trip cheaper"
    )


budget_model = llm.with_structured_output(BudgetModel)


class TripState(BaseModel):
    city: str
    budget: int
    days: int
    plan: str = ""
    total_cost: int = 0
    feedback: str = ""
    tries: int = 0


def plan_trip(state: TripState):
    prompt = f"Plan a {state.days} days trip in city {state.city} in 5 lines"

    # FIX 1: On the final allowed attempt (tries == 2 when max_retries == 3),
    # tell the model to admit if it is not possible within the budget.
    if state.tries == max_retries - 1:
        prompt += (
            " If the trip is not possible in this budget, just say "
            "I can't plan this trip, with a reason."
        )
    if state.feedback:
        prompt += f" The last plan was too expensive. {state.feedback}"

    response = llm.invoke(prompt)
    return {"plan": response.content, "tries": state.tries + 1}


def estimate_budget(state: TripState):
    response = budget_model.invoke(
        f"{state.plan} this is the plan for the trip your job is to preapre a affordable budget for this"
    )
    return {"total_cost": response.total_cost, "feedback": response.feedback}


def is_within_budget(state: TripState):
    if state.total_cost <= state.budget or state.tries >= max_retries:
        return END
    return "plan_trip"


graph = StateGraph(TripState)

graph.add_node("plan_trip", plan_trip)
graph.add_node("check_budget", estimate_budget)

graph.add_edge(START, "plan_trip")
graph.add_edge("plan_trip", "check_budget")
# FIX 2: Explicit path map so the loop back to plan_trip renders in the graph image
graph.add_conditional_edges(
    "check_budget",
    is_within_budget,
    {"plan_trip": "plan_trip", END: END},
)

workflow = graph.compile()
png = workflow.get_graph().draw_mermaid_png()
with open("01_loop_nodes.png", "wb") as f:
    f.write(png)

final_state = workflow.invoke({"city": "Tokyo", "budget": 6, "days": 3})
print(final_state)