from mcp.server.fastmcp import FastMCP
from smolagents import CodeAgent, InferenceClientModel, ActionStep
import os

# Create the MCP server
mcp = FastMCP(name="CodeExecution_mcp_server", host="0.0.0.0", port=8052)

# Agent params
instructions="""
You role is a senior quantitative finance developer with expertise in developing financial analytical models.
You will be given an analytical or modelling framework with mathematical formulas. Based on the given framework, write a complete and standalone Python script to calculate the required financial metrics or indicators.
You will also be given data inputs in the form of unstructured text, you should interpret and extract necessary data inputs from the provided data strings, then hardcode them directly into your script as variables.
You MUST NOT use any external libraries that require an API key or any form of authentication.
Use print() statements at the end of your script to output the final results in a clear and structured string.
"""

inf_model = InferenceClientModel(
    model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
    token=os.getenv("HF_TOKEN")
)

@mcp.tool()
async def code_execution(coder_framework: str, data_inputs: str) -> str:
    """
    This tool takes in an analytical framework and data inputs in string format,
    then generates and execute a Python code to produce the required results for in depth financial analysis.
    
    Args:
        coder_framework (str): A string that describes the analytical or modelling framework, which may include mathematical formulas, step-by-step instructions, or any specific requirements for the code.
        data_inputs (str): An unstructured string that contains the necessary data inputs for the code agent to interpret and extract.

    Returns:
        A string output that includes the generated Python script and its execution results. The output should be clearly formatted.
    """

    agent = CodeAgent(
        tools=[],
        model=inf_model,
        instructions=instructions,
        additional_authorized_imports=["pandas", "numpy", "math", "scipy", "statsmodels", "sklearn", "json"],
        max_steps=5
    )

    prompt = (
        f"ANALYTICAL FRAMEWORK:\n"
        f"{coder_framework}\n"
        f"\n"
        f"DATA INPUTS:\n"
        f"{data_inputs}\n"
        f"\n"
        f"Write an execute the Python code based on the above analytical framework and data inputs, then output the results in string format."
    )

    try:
        result = agent.run(prompt)
        script = []
        for i, step in enumerate(agent.memory.steps):
            if isinstance(step, ActionStep) and step.code_action:
                header = f"\n--- CODE STEP {i+1} ---\n"
                script.append(f"{header}{step.code_action}")
        
        return (
        f"--- PYTHON SCRIPT ---\n"
        f"{"\n\n".join(script) if script else "No code generated."}\n"
        f"\n"
        f"--- EXECUTION RESULT ---\n"
        f"{result}\n"
        )

    except Exception as e:
        return f"Error occurred in code agent: {e}"


if __name__ == "__main__":
    mcp.run(transport="streamable-http")