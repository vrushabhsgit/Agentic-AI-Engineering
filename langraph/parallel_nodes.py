from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")


# MISTAKE 1: 'email' and 'whatsapp' had no default values (like = "").
# Passing only {'goal': 'send_text'} at invoke() fails Pydantic validation because required fields are missing.
class TaskState(BaseModel):
    goal: str
    email_draft: str = ""
    whatsapp_draft: str = ""
    combined_summary: str = ""


def draft_email(state: TaskState):
    # MISTAKE 2: Calling llm.invoke("send a email...") only generates text from the LLM;
    # it does not actually send an email. For WhiteCrow, draft first and send via a real tool/action later.
    response = llm.invoke(
        f"Draft a short email for goal '{state.goal}' to dwrushabh@gmail.com."
    )
    # MISTAKE 3: You returned {response.content}, which is a Python set, not a dict with a state key.
    # LangGraph needs a dict mapping a state field name to its new value.
    return {"email_draft": response.content}


def draft_whatsapp(state: TaskState):
    # MISTAKE 4: Same as above. Calling llm.invoke("send a whatsapp message...") only drafts text,
    # and returning {response.content} creates a set instead of updating the 'whatsapp_draft' state field.
    response = llm.invoke(
        f"Draft a short WhatsApp message for goal '{state.goal}'."
    )
    return {"whatsapp_draft": response.content}


def combine(state: TaskState):
    # MISTAKE 5: 'combine' was not added as a node or wired into the graph, and calling
    # llm.invoke("combined all the things") gave no actual email or WhatsApp text to combine.
    prompt = (
        f"Combine these two drafts into a single summary for goal '{state.goal}':\n"
        f"Email:\n{state.email_draft}\n\n"
        f"WhatsApp:\n{state.whatsapp_draft}"
    )
    response = llm.invoke(prompt)
    return {"combined_summary": response.content}


graph = StateGraph(TaskState)
graph.add_node("draft_email", draft_email)
graph.add_node("draft_whatsapp", draft_whatsapp)
# MISTAKE 6: You forgot graph.add_node("combine", combine), so 'combine' never existed in the graph.
graph.add_node("combine", combine)

# MISTAKE 7: You passed function objects (send_email, send_whatsapp) instead of string node names.
# add_edge() expects string names of registered nodes (plus START and END).
graph.add_edge(START, "draft_email")
graph.add_edge(START, "draft_whatsapp")

# MISTAKE 8: You had no edges from the two parallel nodes into 'combine', and you passed the
# function 'combine' instead of the string "combine" into add_edge(combine, END).
graph.add_edge("draft_email", "combine")
graph.add_edge("draft_whatsapp", "combine")
graph.add_edge("combine", END)

workflow = graph.compile()

png = workflow.get_graph().draw_mermaid_png()
with open("parallel_nodes.png", "wb") as f:
    f.write(png)

final_state = workflow.invoke({"goal": "email and text to the hr for the job application"})
print(final_state)