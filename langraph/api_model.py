from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")


class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="sentiment of the review"
    )


class ReviewState(BaseModel):
    review: str
    sentiment: str = ""
    reply: str = ""


# Fix 1: Use `llm` instead of `model`
sentiment_model = llm.with_structured_output(Sentiment)


def check_sentiment(state: ReviewState):
    response = sentiment_model.invoke(
        f"What is the sentiment of the review: {state.review}?"
    )
    # Fix 2: Access `.sentiment` on the Pydantic object instead of `.content`
    return {"sentiment": response.sentiment}


def positive_reply(state: ReviewState):
    response = llm.invoke(
        f"Write a short thank you reply to this review:\n{state.review}"
    )
    return {"reply": response.content}


def negative_reply(state: ReviewState):
    response = llm.invoke(
        f"Write a short apology reply to this review:\n{state.review}"
    )
    return {"reply": response.content}


# Fix 3: Define the missing `neutral_reply` node function
def neutral_reply(state: ReviewState):
    response = llm.invoke(
        f"Write a short polite acknowledgment reply to this review:\n{state.review}"
    )
    return {"reply": response.content}


def route_sentiment(
    state: ReviewState,
) -> Literal["positive_reply", "negative_reply", "neutral_reply"]:
    if state.sentiment == "positive":
        return "positive_reply"
    elif state.sentiment == "neutral":
        return "neutral_reply"
    return "negative_reply"


graph = StateGraph(ReviewState)

graph.add_node("check_sentiment", check_sentiment)
graph.add_node("positive_reply", positive_reply)
graph.add_node("negative_reply", negative_reply)
graph.add_node("neutral_reply", neutral_reply)

graph.add_edge(START, "check_sentiment")
graph.add_conditional_edges('check_sentiment', route_sentiment)
graph.add_edge('positive_reply', END)
graph.add_edge('negative_reply', END)
graph.add_edge('neutral_reply', END)

workflow = graph.compile()

png = workflow.get_graph().draw_mermaid_png()
with open('api_model.png', 'wb') as f:
    f.write(png)

print(workflow.invoke({"review": "The app is ok. and working."}))