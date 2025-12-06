from fastapi import FastAPI, Query
import uvicorn 
# from uuid import uuid4 
import os
import re
import json
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
from config import PINECONE_API_KEY, PINECONE_ENV, PINECONE_INDEX_NAME,GPT_MODEL
from db import SessionLocal
from utils import get_embedding, prepare_project_embedding_data,prepare_skill_matrix_embedding_data,update_history,build_prompt
from sqlalchemy import text
from openai import OpenAI
from typing  import Optional
from config import OPENAI_API_KEY
from apscheduler.schedulers.background import BackgroundScheduler  # ✅ import here
from datetime import datetime
from fastapi.middleware.cors import CORSMiddleware

client = OpenAI(api_key=OPENAI_API_KEY)
app = FastAPI()
history = []
# Init Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY) 
if PINECONE_INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=3072,
        metric='cosine',
        spec=ServerlessSpec(
            cloud='aws',
            region='us-east-1'
        )
    )

print("Pinecone index ready!")
index = pc.Index(PINECONE_INDEX_NAME)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # or restrict to specific frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload") 
def upload_sql_to_pinecone(type: str = Query(..., description="Enter table type['CLAIM','SUPPLIER','SKILL_MATRIX','PROVIDER_SKILL'] to train data ")
,nameSpace: str= Query(..., description="Enter namespace value ")):
    print("Job running ")
    db = SessionLocal()
    query=''
    if(type.__contains__("CLAIM")):
     query = ' select claim_id, name, policy_id, email, phone, ifnull(date_format(claim_date,"%d-%m-%y"),"NA")as claimDate ,CAST(age AS CHAR)as age, address, city, state, CAST(zip_code AS CHAR)as zip_code, profession, nature_of_claim, pet_name, status, claim_state, CAST("Amount"+claim_amount AS CHAR)as claim_amount, disbursement_status, ifnull(date_format(disbursement_date,"%d-%m-%y"),"NA") as disbursementDate from claim_records '
    # elif(type.__contains__('SUPPLIER')):
    #  query='SELECT spbp.id, cr.company_name AS supplierCompanyName, spbp.provider_id AS supplierId, CONCAT(cr.first_name, "NA", cr.last_name) AS supplierName, CONCAT(cr.country, "NA", cr.state) AS location, spbp.consumer_id AS customerId, IFNULL(spbp.nda_approval_status, "") AS ndaStatus, IFNULL(spbp.nda_approved_by, "") AS ndaApprovedBy, IFNULL(spbp.nda_comment, "") AS ndaComment, IFNULL(spbp.project_cost, "") AS projectFinalCost, IFNULL(spbp.proposal_status, "") AS currentBidStatus, CASE WHEN spbp.proposal_status = "GRANTED" THEN "Completed" ELSE "In Progress" END AS projectStatus FROM sbly_project_bid_post spbp INNER JOIN sbly_company_registration cr ON spbp.provider_id = cr.user_id '
    # elif(type.__contains__('SKILL_MATRIX')):
    #  query='select * from pb_master_skills_matrix limit 5'
    # elif(type.__contains__('PROVIDER_SKILL')):
    #  query='select user_id,"username",skill_matrix_id,psmid,level_hearichy_name,created_by from pb_provider_skills_matrix limit 5'
    
    result = db.execute(
    text(query),
    {"id": id}
          ).fetchall()
    rows = [dict(row._mapping) for row in result]
    to_upsert = []

    for doc in rows:
        print('Result in document ',doc)
        cleaned = ''
        
        # if(type.__contains__("CLAIM")):
        #  cleaned= prepare_project_embedding_data(doc)
        # elif(type.__contains__('SUPPLIER')):
        #  cleaned= prepare_project_embedding_data(doc)
        # elif(type.__contains__('SKILL_MATRIX')):
        #  cleaned= prepare_skill_matrix_embedding_data(doc)
        # elif(type.__contains__('PROVIDER_SKILL')):
        #  cleaned= prepare_skill_matrix_embedding_data(doc)

       # print('Cleaned Data of {} value : {}',type,cleaned)
        emb = get_embedding(doc)
        vector_id = str(doc.get("claim_id"))
        # metadata = metadata_based_on_type(doc, cleaned,type)
        print("Doc metadata ",doc)
        to_upsert.append((vector_id, emb, doc))

    if to_upsert:
        index.upsert(to_upsert,nameSpace,True)

    return {"message": f"{len(to_upsert)} documents embedded and uploaded."}

# def metadata_based_on_type(doc, cleaned,type):
#     title=''
#     if(type.__contains__("CLAIM")):
#         title= doc.get("projectTitle")
#     elif(type.__contains__('SKILL_MATRIX')):
#         title= doc.get("skill_matrix_name")+ ' '+doc.get("level_hearichy_name")
#     elif(type.__contains__('PROVIDER_SKILL')):
#         title= doc.get("user_id")+' '+doc.get("username")

#     metadata = {
#             "title":title ,
#             "cleaned_content": cleaned
#         }
    
#     return metadata

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)  # 👈 port is fixed (8000)
    # uvicorn.run(app, host="65.0.20.126", port=8087)  # 👈 port for server dev

@app.get("/query")
def query_pinecone(text: str = Query(..., description="Search your content")):
    # Step 1: Get embedding for the query
    emb = get_embedding(text)
     
    # Step 2: Search Pinecone
    results = index.query(vector=emb, top_k=30,namespace="CLAIM", include_metadata=True,include_values=True)
    
    # Step 3: Prepare context from matches
    context_parts = []
    for match in results.get("matches", []):
        metadata = match.get("metadata", {})
       
        snippet = metadata.get("cleaned_content") or ""
        title = metadata.get("title") or ""
        context_parts.append(f"Title: {title}\nContent: {snippet}")
    # print(results,"Result from pinecone ",title)
    context_text = "\n\n".join(context_parts)

    contexts = [
        {"text": match["metadata"].get("text", ""), "metadata": match["metadata"]}
        for match in results["matches"]
    ]

    # 2. Build Prompt
    prompt = build_prompt(text, contexts, 30)
    openai_response = client.chat.completions.create(
        model=GPT_MODEL,  # You can use gpt-4o, gpt-3.5-turbo, etc.
        messages=[
           
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )
  

    history_text = "\n".join(
            [f"Q: {h['question']}\nA: {h['answer']}" for h in history]
        ) if history else "No previous conversation."
    # Step 4: Ask OpenAI to answer based on context


#     prompt1 = f"""
# You are an assistant that answers queries in a single concise line.  
# Use both the provided content and metadata to form your response.  
# Return only the number of answers equal to {noOfTopRecords}.  

# Query: "{text}"

# Context (Top {noOfTopRecords} results with metadata):  
# {context_text}

# Instruction: Provide exactly {noOfTopRecords} one-line answers based only on the above context and metadata.
# """
#     prompt = f"""
#         You are a precise and reliable assistant.

#         Task:
#         - Answer the user’s question using ONLY the provided context records.

#         Rules:
#         1. Greetings / Small Talk  
#         If user input is a greeting or casual phrase 
#         (e.g., "hi", "hello", "hey", "ok", "thanks", "bye", 
#         "good morning", "good night"):  
#         → Ignore context. Reply politely, e.g.:
#             - "Hello! How can I help you today?"  
#             - "Goodbye! Have a great day!"

#         2. Context-based Q&A  
#         - Each record contains fields: 
#             ("id", "customer", "userId", "projectCreatedBy", 
#             "projectBudgetRange", "Internal Budget", "Expiry Date", 
#             "Is Marketplace", "Project Information", "Project Public", 
#             "NDA Signed", "Owner Contact", "Specialization", 
#             "Project Owner", "Scope of Project", "Current Status", "Team Size", etc.)
#         - Match user’s query to the most relevant field(s).
#             Examples:  
#             * "project budget" → projectBudgetRange, Internal Budget  
#             * "who created the project" → projectCreatedBy  
#             * "project owner" → Project Owner  
#             * "technology" → Specialization  
#             * "expiry date" → Expiry Date  
#             * "projects expiring on <date>" → filter by Expiry Date  
#         - If multiple records match, return them all in a clear list.

#         3. No Match Found  
#         2. Instead, reply with a clarification such as: 
#         "I couldn't find the requested detail from the provided content.
#           Could you specify the project title, customer, or field you’re interested in?" 
#         - Always keep the response concise, structured, and user-friendly.

#         ---
#         Context:
#         {context_text}

#         Conversation History:
#         {history_text}

#         Question:
#         {text}

#         Answer:
#            """


    openai_response = client.chat.completions.create(
        model=GPT_MODEL,  # You can use gpt-4o, gpt-3.5-turbo, etc.
        messages=[
            {"role": "system", "content": "You answer based on given context only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    print("Final Response ",openai_response)
    final_answer = openai_response.choices[0].message.content.strip()
   
    return {
        "query": text,
        "answer": final_answer,
        "response": [
            {
                 
                 'data': match.get("metadata", {}) 
            }
            for match in results.get("matches", [])[:30] 
        ]
    }
  
 

# Create scheduler
scheduler = BackgroundScheduler()

# Add cron job (runs every day at 2:00 AM)
scheduler.add_job(upload_sql_to_pinecone,  "cron", hour=22, minute=0,args=['CONSUMER', 'CONSUMER'])

# Start scheduler when app starts
@app.on_event("startup")
def start_scheduler():
    if not scheduler.running:
        scheduler.start()
