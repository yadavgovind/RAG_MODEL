from openai import OpenAI
from config import OPENAI_API_KEY
import re
from bs4 import BeautifulSoup
from datetime import date
from datetime import datetime
from typing import List, Dict
import json
client = OpenAI(api_key=OPENAI_API_KEY)

def get_embedding(text: str):
    if not isinstance(text, str):
        text = json.dumps(text)   
    response = client.embeddings.create(
        model="text-embedding-3-large",  # or "text-embedding-3-large"
        input=text
    )
    return response.data[0].embedding


def clean_html(raw_html):
    """Remove HTML tags and decode HTML entities."""
    clean_text = re.sub(r'<.*?>', ' ', raw_html or '')  # Remove tags
    clean_text = re.sub(r'\s+', ' ', clean_text)  # Normalize spaces
    return clean_text.strip()

def format_bool(value) -> str:
    """Convert MySQL tinyint/byte values to Yes/No."""
    if value in (1, "1", b"\x01", True, "true", "True"):
        return "Yes"
    if value in (0, "0", b"\x00", False, "false", "False"):
        return "No"
    return str(value)  # fallback

def format_date(value) -> str:
    """Convert date/datetime to standard string format."""
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")  # e.g. 2023-07-30
    return str(value) if value else None

def clean_html(raw_html: str) -> str:
    """Remove HTML tags and return clean text."""
    import re
    if not raw_html:
        return None
    return re.sub(r"<.*?>", "", raw_html).replace("\xa0", " ").strip()

def prepare_project_embedding_data(project: dict) -> str:
    """
    Extracts fields from project dict and converts to readable embedding text.
    """
    important_fields = [
        ("id", project.get("id")),
        ("customer", project.get("customer")),
        ("userId", project.get("userId")),

        ("supplierCompanyName", project.get("supplierCompanyName")),
         ("supplierId", project.get("supplierId")),
         ("supplierName", project.get("supplierName")),
         ("location", project.get("location")),
         ("customerId", project.get("customerId")),
         ("ndaStatus", project.get("ndaStatus")),
          ("ndaStatus", project.get("ndaStatus")),


        ("projectCreatedBy", project.get("projectCreatedBy")),
        ("projectBudgetRange", project.get("projectBudgetRange")),
        ("Internal Budget", f"${project.get('projectInternalBudget')}" if project.get("projectInternalBudget") else None),
        ("Expiry Date", format_date(project.get("projectExpireDate"))),
        ("Is Marketplace", format_bool(project.get("isprojectInMarket"))),
        ("Project Information", clean_html(project.get("projectInformation"))),
        ("Project Public", format_bool(project.get("projectForPublic"))),
        ("NDA Signed", format_bool(project.get("isNdaSigned"))),
        ("Owner Contact", project.get("projectOwnerNumber")),
        ("Specialization", project.get("projectSpecilization")),
        ("Project Owner", project.get("projectOwner")),
        ("Scope of Project", clean_html(project.get("scopeOfProject"))),
        ("Current Status", project.get("currentProjectStatus")),
        ("Team Size", project.get("project_team_size")),
    ]

    text_parts = []
    for label, value in important_fields:
        if value is not None and str(value).strip() != "":
            text_parts.append(f"{label}: {value}")

    return "\n".join(text_parts)



def update_history(history: List[Dict[str, str]], question: str, answer: str) -> List[Dict[str, str]]:
    """
    Append the latest Q&A to history.
    """
    history.append({"question": question, "answer": answer})
    return history



# # use chatgpt to create better embeding text
# def prepare_project_embedding_data(project: dict) -> str:
#     """
#     Extracts important fields from the project dict and returns
#     a clean text suitable for embeddings.
#     """
#     important_fields = [
#         ("Project ID", project.get("id")),
#         ("Customer", project.get("customer")),
#         ("User ID", project.get("userId")),
#         ("Created By", project.get("projectCreatedBy")),
#         ("Budget Range", project.get("projectBudgetRange")),
#         ("Internal Budget", f"${project.get('projectInternalBudget')}" if project.get("projectInternalBudget") else None),
#         ("Expiry Date", str(project.get("projectExpireDate")) if isinstance(project.get("projectExpireDate"), date) else None),
#         ("Is Marketplace", "Yes" if project.get("isprojectInMarket") else "No"),
#         ("Project Information", project.get("projectInformation")),
#         ("Project Public", "Yes" if project.get("projectForPublic") else "No"),
#         ("NDA Signed", "Yes" if project.get("isNdaSigned") else "No"),
#         ("Owner Contact", project.get("projectOwnerNumber")),
#         ("Specialization", project.get("projectSpecilization")),
#         ("Project Owner", project.get("projectOwner")),
#         ("Scope of Project", project.get("scopeOfProject")),
#         ("Current Status", project.get("currentProjectStatus")),
#         ("Team Size", project.get("project_team_size")),
#     ]

#     # Build a cleaned string
#     text_parts = []
#     for label, value in important_fields:
#         if value:
#             text_parts.append(f"{label}: {value}")

#     return "\n".join(text_parts)

def prepare_skill_matrix_embedding_data(skill_matrix: dict) -> str:
    """
    Extracts important fields from the skill_matrix dict and returns
    a clean text suitable for embeddings.
    """
    important_fields = [
        ("Skill Matrix ID", skill_matrix.get("skill_matrix_id")),
        ("Skill Matrix Name", skill_matrix.get("skill_matrix_name")),
        ("Description", skill_matrix.get("skill_matrix_description")),
        ("Hierarchy Name", skill_matrix.get("level_hearichy_name")),
        ("Level", skill_matrix.get("level")),
        ("Level 1", skill_matrix.get("level_1")),
        ("Level 2", skill_matrix.get("level_2")),
        ("Level 3", skill_matrix.get("level_3")),
        ("Level 4", skill_matrix.get("level_4")),
        ("Level 5", skill_matrix.get("level_5")),
        ("Level 6", skill_matrix.get("level_6")),
        ("Level 7", skill_matrix.get("level_7")),
        ("Parent ID", skill_matrix.get("parent_id")),
        ("Status", "Active" if skill_matrix.get("status") else "Inactive"),
        ("Created By", skill_matrix.get("created_by")),
        ("Created On", datetime.fromtimestamp(skill_matrix["created_epoch_time"] / 1000).strftime("%Y-%m-%d %H:%M:%S") 
            if skill_matrix.get("created_epoch_time") else None),
        ("Updated By", skill_matrix.get("updated_by")),
        ("Updated On", datetime.fromtimestamp(skill_matrix["updated_epoch_time"] / 1000).strftime("%Y-%m-%d %H:%M:%S") 
            if skill_matrix.get("updated_epoch_time") else None),
        ("Is Deleted", "Yes" if skill_matrix.get("is_deleted") else "No"),
        ("Is Subcategory", "Yes" if skill_matrix.get("is_subcategory") else "No"),
    ]
    text_parts = [
        f"{label}: {value}" 
        for label, value in important_fields 
        if value not in [None, "", []]
    ]
    
    return "\n".join(text_parts) 

def record_to_searchable_text(record: dict) -> str:
    # Remove HTML from values
    def clean_html(raw_html):
        if not raw_html:
            return ""
        return BeautifulSoup(str(raw_html), "html.parser").get_text(separator=" ", strip=True)

    # Only keep meaningful fields for search
    important_fields = {
        "project_title": "Project Title",
        "short_description": "Short Description",
        "project_background": "Background",
        "project_scope_goal": "Scope & Goals",
        "budget_range": "Budget Range",
        "internal_budget": "Internal Budget",
        "currency": "Currency",
        "project_team_size": "Team Size",
        "start_date": "Start Date",
        "end_date": "End Date",
        "project_status": "Status",
        "project_owner": "Owner",
    }

    # Build human-friendly sentences
    lines = []
    for field, label in important_fields.items():
        value = clean_html(record.get(field, ""))
        if value:
            lines.append(f"{label}: {value}")

    # Combine into a single block
    return "\n".join(lines)



def build_prompt(query: str, contexts: List[dict], top_k: int):
    context_text = ""
    for i, item in enumerate(contexts, 1):
        context_text += f"{i}. Document: \"{item['text']}\"\n   Metadata: {item['metadata']}\n"

    prompt = f"""
You are a helpful assistant. Answer the user's query using only the information found in the context.

Query:
{query}

Context:
{context_text}

Instructions:
- Base your answer strictly on the context. Do not use outside knowledge.
- If the question is asking for a count, return only the number with no explanation.
- Otherwise, provide up to {top_k} concise answers.
- Each answer should be clear, natural, and fit in a single short line.
- If the context does not contain the answer, reply: "No answer found in context."
"""
    return prompt.strip()