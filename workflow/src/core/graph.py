from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
import core.agents as agent
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from typing import Optional, TypedDict
from pydantic_ai.usage import UsageLimits

# State
class AgentState(TypedDict):
    user_query: str
    consultant_output: Optional[str]
    plan_output: Optional[dict]
    data_output: Optional[str]
    coder_output: Optional[str]
    validator_output: Optional[dict]
    iteration: int
    answer: Optional[str]

# Agent Nodes
async def consultant_node(state: AgentState):
    prompt = (
        f"USER QUERY:\n"
        f"{state["user_query"]}\n"
        f"\n"
        f"Based on above user query, provide your recommendations or strategies on how to resolve it using your financial expertise."
    )
    result = await agent.consultant.run(prompt)
    consultant_output = result.output
    return {"consultant_output": consultant_output}

async def planner_node(state: AgentState):
    validator_feedback = f"\n\nQA FEEDBACK:\n{state["validator_output"]["feedback"]}" if state["iteration"] > 0 else ""
    plan_context = (
        f"USER QUERY:\n"
        f"{state["user_query"]}\n"
        f"\n"
        f"CONSULTANT RECOMMENDATIONS:\n"
        f"{state["consultant_output"] if state["consultant_output"] else "N/A"}\n"
        f"{validator_feedback}"
    )
    prompt = f"Create the execution plan based on the context as follows:\n\n{plan_context}"
    result = await agent.planner.run(prompt)
    plan_output: agent.PlanSchema = result.output

    return {"plan_output": plan_output.model_dump()}

async def data_researcher_node(state: AgentState):
    data_context = f"DATA REQUIREMENTS:\n{state["plan_output"]["data_requirements"]}"
    prompt = f"Fetch the data based on the data requirements below:\n\n{data_context}"
    result = await agent.data_researcher.run(prompt, usage_limits=UsageLimits(request_limit=3))
    data_output = result.output

    return {"data_output": data_output}

async def coder_node(state: AgentState):
    coder_framework = state["plan_output"]["coder_framework"]
    tool_args = {
        "coder_framework": coder_framework,
        "data_inputs": state["data_output"] if state["data_output"] else ""
    }

    # Run code execution mcp tool
    async with streamable_http_client("http://127.0.0.1:8052/mcp", http_client=agent.http_client) as stream:
        async with ClientSession(stream[0], stream[1]) as session:
            await session.initialize()
            result = await session.call_tool("code_execution", arguments=tool_args)

    coder_output = result.content[0].text if len(result.content) > 0 else "No output from code execution tool."

    return {"coder_output": coder_output}

async def validator_node(state: AgentState):
    validation_context = (
        f"USER QUERY:\n"
        f"{state["user_query"]}\n"
        f"\n"
        f"CONSULTANT RECOMMENDATIONS:\n"
        f"{state["consultant_output"]}\n"
        f"\n"
        f"PLANNER REASONING:\n"
        f"{state["plan_output"]["reasoning"]}\n"
        f"\n"
        f"GENERATED PLAN:\n"
        f"needs_data: {state["plan_output"]["needs_data"]}\n"
        f"needs_coder: {state["plan_output"]["needs_coder"]}\n"
        f"data_requirements:\n{state["plan_output"]["data_requirements"]}\n"
        f"coder_framework:\n{state["plan_output"]["coder_framework"]}\n"
        f"\n"
        f"RETRIEVED DATA:\n"
        f"{state["data_output"] if state["plan_output"]["needs_data"] else "N/A"}\n"
        f"\n"
        f"CODER OUTPUT:\n"
        f"{state["coder_output"] if state["plan_output"]["needs_coder"] else "N/A"}"
    )
    prompt = f"Validate the execution of the workflow based on the context below. Follow the EVALUATION CHECKLIST strictly and provide detailed feedback based on the checklist.\n\n{validation_context}"
    result = await agent.validator.run(prompt)
    validator_output: agent.ValidationSchema = result.output

    return {
        "validator_output": validator_output.model_dump(),
        "iteration": state["iteration"] + 1
    }

async def analyst_node(state: AgentState):
    data_output = f"\n\nDATA - OUTPUT BY DATA RESEARCHER:\n{state["data_output"]}\n" if state["plan_output"]["needs_data"] else ""
    coder_output = f"\n\nCALCULATION/MODELLING RESULTS - OUTPUT BY CODER:\n{state["coder_output"].split("--- EXECUTION RESULT ---")[-1].strip()}" if state["plan_output"]["needs_coder"] else ""
    analysis_context = (
        f"INITIAL USER QUERY:\n"
        f"{state["user_query"]}\n"
        f"{data_output}"
        f"{coder_output}"
    )
    prompt = f"Provide a comprehensive analysis or answer to the query based on the context below.\n\n{analysis_context}"
    result = await agent.analyst.run(prompt)
    answer = result.output

    return {"answer": answer}

# Routers
def plan_router(state: AgentState):
    if not state["plan_output"]["needs_data"] and not state["plan_output"]["needs_coder"]:
        return "validator_node" 
    if state["plan_output"]["needs_coder"] and not state["plan_output"]["needs_data"]:
        return "coder_node"
    if state["plan_output"]["needs_data"]:
        return "data_researcher_node"

def data_router(state: AgentState):
    if state["plan_output"]["needs_coder"]:
        return "coder_node"
    else:
        return "validator_node"

def validation_router(state: AgentState):

    if state["iteration"] >= 3:
        print("Maximum iterations reached. Routing to analyst for final answer generation.\n")
        return "analyst_node"

    if state["validator_output"]["is_valid"]:
        return "analyst_node"
    else:
        return "planner_node"
    
# Graph Definition
def build_graph(interrupt=False):
    builder = StateGraph(AgentState)

    builder.add_node("consultant_node", consultant_node)
    builder.add_node("planner_node", planner_node)
    builder.add_node("data_researcher_node", data_researcher_node)
    builder.add_node("coder_node", coder_node)
    builder.add_node("validator_node", validator_node)
    builder.add_node("analyst_node", analyst_node)

    builder.add_edge(START, "consultant_node")
    builder.add_edge("consultant_node", "planner_node")
    builder.add_conditional_edges("planner_node", plan_router)
    builder.add_conditional_edges("data_researcher_node", data_router)
    builder.add_edge("coder_node", "validator_node")
    builder.add_conditional_edges("validator_node", validation_router)
    builder.add_edge("analyst_node", END)

    if interrupt:
        graph = builder.compile(
            checkpointer=MemorySaver(), 
            interrupt_after=[
                "consultant_node", 
                "planner_node", 
                "data_researcher_node", 
                "coder_node", 
                "validator_node"
            ]
        )
    else:
        graph = builder.compile()
    
    graph.name = "FinancialAnalystGraph"
    
    return graph