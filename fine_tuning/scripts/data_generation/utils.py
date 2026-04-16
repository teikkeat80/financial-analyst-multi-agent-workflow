import fitz
import pandas as pd
import os
import json

# Helper function for processing table of contents CSVs
def process_toc(toc_csv_path, target_hierarchy=2, include_problems=False):
    df = pd.read_csv(toc_csv_path)
    
    # Create columns and context variables
    for i in range(1, target_hierarchy):
        df[f"level_{i}_topic"] = None

    df["keep_row"] = False

    context_topics = {f"level_{i}_topic": None for i in range(1, target_hierarchy)}

    # Function to select row and populate context
    def select_row(idx, current_hierarchy):

        for i in range(1, current_hierarchy):
            df.at[idx, f"level_{i}_topic"] = context_topics[f"level_{i}_topic"]

        df.at[idx, "keep_row"] = True

    # Main loop
    for idx, current_row in df.iterrows():
        if idx + 1 < len(df):
            if current_row["hierarchy"] < target_hierarchy:
                next_row = df.iloc[idx + 1]
                if next_row["from page"] > current_row["to page"]:
                    select_row(idx, current_row["hierarchy"])
                else:
                    context_topics[f"level_{current_row["hierarchy"]}_topic"] = current_row["section title"]
            elif current_row["hierarchy"] == target_hierarchy:
                select_row(idx, current_row["hierarchy"])
        else: # Handle last row
            if current_row["hierarchy"] <= target_hierarchy:
                select_row(idx, current_row["hierarchy"])

    # Clean up dataframe
    df = df[df["keep_row"]]
    level_cols = [col for col in df.columns if col.startswith("level_")]
    df["parent"] = (
        df[[col for col in df.columns if col.startswith("level_")]]
        .astype(str)
        .apply(lambda row: ", ".join(v for v in row if v and v.lower() != ""), axis=1)
    )
    df = df.drop(columns=["keep_row", "hierarchy"] + level_cols)

    # Optionally exclude practice problems and solutions
    if not include_problems:
        df_final = df[(df["section title"]!="Practice Problems") & (df["section title"]!="Solutions")]
    else:
        df_final = df

    return df_final.reset_index()

# Helper function to extract pdf chunk based on page numbers
def get_chunk(pdf_path, start_page, end_page, temp_file="temp.pdf"):
    pdf_doc = fitz.open(pdf_path)
    sub_doc = fitz.open()
    sub_doc.insert_pdf(pdf_doc, from_page=start_page-1, to_page=end_page-1)
    sub_doc.save(temp_file)
    sub_doc.close()
    pdf_doc.close()  
    
    return temp_file

# Helper functions for state management to limit API calls during dataset generation
def load_state(state_file="state.json"):
    if os.path.exists(state_file):
        with open(state_file, "r") as f:
            return json.load(f)
    return {}

def save_state(state, state_file="state.json"):
    with open(state_file, "w") as f:
        json.dump(state, f)