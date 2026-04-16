from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from core.graph import build_graph
import argparse
import asyncio

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["debug", "local"], default="local", help="Run mode")
args = parser.parse_args()
MODE = args.mode

if MODE == "debug":
    import logging
    import logfire

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    logfire.configure()
    logfire.instrument_pydantic_ai()

async def run_debug():
    print("[================ Human-in-the-Loop Mode ================]\n")

    app = build_graph(interrupt=True)
    config = {"configurable": {"thread_id": "thread_1"}}
    print("Please enter your query:")
    user_query = input(">  ")

    initial_state = {
        "user_query": user_query,
        "consultant_output": None,
        "plan_output": None,
        "data_output": None,
        "coder_output": None,
        "validator_output": None,
        "iteration": 0,
        "answer": None
    }
    
    await app.ainvoke(initial_state, config=config)

    while True:
        state_snapshot = app.get_state(config)
        state = state_snapshot.values
        # End loop
        if not state_snapshot.next:
            print("\n✅ GRAPH EXECUTION COMPLETE!")
            print("\n================ FINAL ANSWER ================\n")
            print(state["answer"])
            break
        
        print("\n==============================================\n")
        print(f"⏸️  GRAPH PAUSED. Next node to run: {state_snapshot.next}")
        print("\n==============================================\n")
        print(
            f"[State Snapshot - Iteration {state["iteration"]}]\n"
            f"================ USER QUERY ================\n"
            f"User Query: {state["user_query"]}\n"
            f"\n"
            f"================ CONSULTANT RECOMMENDATIONS ================\n"
            f"{state["consultant_output"] if state["consultant_output"] else "N/A"}\n"
            f"\n"
            f"================ CURRENT PLAN ================\n"
            f"--- REASONING ---\n"
            f"{state["plan_output"]["reasoning"] if state["plan_output"] else "N/A"}\n"
            f"\n"
            f"--- PLAN DETAILS ---\n"
            f"needs_data: {state["plan_output"]["needs_data"] if state["plan_output"] else "N/A"}\n"
            f"needs_coder: {state["plan_output"]["needs_coder"] if state["plan_output"] else "N/A"}\n"
            f"\n"
            f"data_requirements: \n"
            f"{state["plan_output"]["data_requirements"] if state["plan_output"] and state["plan_output"]["needs_data"] else "N/A"}\n"
            f"\n"
            f"coder_framework: \n"
            f"{state["plan_output"]["coder_framework"] if state["plan_output"] and state["plan_output"]["needs_coder"] else "N/A"}\n"
            f"\n"
            f"================ DATA OUTPUT ================\n"
            f"{state["data_output"] if state["data_output"] else "N/A"}\n"
            f"\n"
            f"================ CODER OUTPUT ================\n"
            f"{state["coder_output"] if state["coder_output"] else "N/A"}\n"
            f"\n"
            f"================ VALIDATOR FEEDBACK ================\n"
            f"is_valid: {state["validator_output"]["is_valid"] if state["validator_output"] else "N/A"}\n"
            f"\n"
            f"--- FEEDBACK DETAILS --- \n"
            f"{state["validator_output"]["feedback"] if state["validator_output"] else "N/A"}\n"
        )
        print("\n==============================================\n")

        cmd = input("\nPress Enter to continue, 'q' to quit: ").strip().lower()
        
        if cmd == "q":
            print("Shutting down...")
            break

        print("\nResuming graph execution...\n")
        await app.ainvoke(None, config=config)
    
    return

async def run_local():

    app = build_graph()
    print("Please enter your query (or 'q' to quit):")
    user_query = input(">  ")

    if user_query.strip().lower() == "q":
        print("Shutting down...")
        return

    initial_state = {
        "user_query": user_query,
        "consultant_output": None,
        "plan_output": None,
        "data_output": None,
        "coder_output": None,
        "validator_output": None,
        "iteration": 0,
        "answer": None
    }
    
    state = await app.ainvoke(initial_state)

    print("\nExecuting graph. Please wait...\n")

    print("\n✅ GRAPH EXECUTION COMPLETE!")
    print("\n================ FINAL ANSWER ================\n")
    print(state["answer"])

    return


async def main():
    print("==================================================================================\n")
    print("                           🤖 Financial Analyst Agent                             ")
    print("\n==================================================================================\n")

    if MODE == "debug":
        await run_debug()
    elif MODE == "local":
        await run_local()

if __name__ == "__main__":
    asyncio.run(main())