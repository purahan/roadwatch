"""
RoadWatch Smart Chatbot Engine
Hybrid: TF-IDF for retrieval + SmolLM2-360M-Instruct for natural phrasing.
Zero external API credits - runs entirely locally!
"""
import threading
import re
import numpy as np
from difflib import get_close_matches
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Knowledge Base ──
KNOWLEDGE = [
    {"keys":["authority","who is responsible","complaint to whom","report to","nhai","pwd","panchayat","responsible","which department","government body"],
     "topic":"road_authority",
     "answer":"Road authorities in India:\n\n**NH (National Highway)** - NHAI Regional Office (Helpline: 1033, Portal: nhai.gov.in)\n**SH (State Highway)** - TN Highways Dept, Chief Engineer (Helpline: 1800-425-0101)\n**MDR/ODR (District Roads)** - District Executive Engineer, PWD (Helpline: 1800-425-0101)\n**Village Roads** - Gram Panchayat / DRDA (Helpline: 104, Portal: tnrd.gov.in)\n\nYou can use the Road Type Classifier tool to automatically identify which authority handles a specific road."},
    {"keys":["pothole","crack","report","damage","broken","waterlog","defect","issue","road problem","bad road","poor condition","dangerous"],
     "topic":"report_defect",
     "answer":"Here's how to report a road defect:\n\n1. Navigate to the **File Complaint** section\n2. Enter the road details and describe the issue\n3. Our AI system automatically classifies the severity level\n4. The complaint gets routed to the responsible authority\n5. You'll receive a complaint ID and expected resolution timeline\n\nFor emergencies: Police 100 | Ambulance 108 | NHAI 1033"},
    {"keys":["budget","money","spent","cost","sanctioned","expenditure","lakh","crore","fund","spending","allocation","financial","corrupt","misuse","leakage"],
     "topic":"budget",
     "answer":"Road budget transparency data is sourced from:\n\n**OMMAS Portal** (pmgsy.dord.gov.in) - Shows sanctioned vs actual spent amounts for PMGSY roads\n**data.gov.in** - MoRTH road expenditure statistics at national level\n**GeoSadak** (geosadak-pmgsy.nic.in) - GPS-mapped road data with financial overlays\n\nOur **Budget Anomaly Detector** uses ML to compare spending against road quality. If there's a significant gap, it flags potential fund misuse and recommends filing an RTI."},
    {"keys":["pmgsy","5 year","five year","maintenance","warranty","contractor liable","escrow","pradhan mantri","gram sadak","rural road"],
     "topic":"pmgsy",
     "answer":"Under the Pradhan Mantri Gram Sadak Yojana (PMGSY):\n\nEvery contractor has a **mandatory 5-year maintenance contract** after road construction. The maintenance funds are held in a **separate escrow account** to prevent misuse. If a road deteriorates within 5 years, the **original contractor is legally liable** for repairs at their own cost.\n\nCitizens can file RTI requests to obtain contractor details, maintenance records, and inspection reports. Our Contractor Accountability Index tracks contractor performance across projects."},
    {"keys":["contractor","grade","blacklist","quality","accountability","index","rating","performance","builder","construction company"],
     "topic":"contractor",
     "answer":"Our Contractor Accountability Index grades contractors based on their track record:\n\n**Grade A** - Average quality score >= 8.0 (Excellent, preferred for new contracts)\n**Grade B** - Average quality >= 6.0 (Good, monitor periodically)\n**Grade C** - Average quality >= 4.0 (Below average, needs close monitoring)\n**Grade D** - Average quality < 4.0 (Poor, recommended for blacklisting)\n\nYou can view the complete contractor index with road-wise breakdowns in the Road Data section."},
    {"keys":["tambaram","chengalpattu","mudichur","kelambakkam","mamallapuram","omr","gst","chennai","kanchipuram","sholinganallur"],
     "topic":"local_roads",
     "answer":"For roads in the Tambaram/Chengalpattu/Chennai area:\n\n**GST Road (NH 45)** - NHAI Regional Office, Chennai (Helpline: 1033)\n**OMR / IT Expressway** - NHAI (Helpline: 1033)\n**ECR (East Coast Road)** - TN Highways Department\n**District roads (MDR/ODR)** - Executive Engineer, PWD Division, Chengalpattu\n**Village roads** - Local Gram Panchayat / DRDA\n\nYou can file a complaint on our platform and we'll automatically route it to the correct authority based on the road type."},
    {"keys":["emergency","helpline","phone","contact","call","number","accident","ambulance","police","fire"],
     "topic":"emergency",
     "answer":"Emergency Contacts:\n\nPolice: **100**\nAmbulance: **108**\nNHAI Helpline: **1033**\nTN PWD: **1800-425-0101**\nMoRTH (Ministry): **1800-11-6060**\nFire: **101**\nDisaster Management: **1078**\nWomen Helpline: **181**\n\nFor road accidents, call 108 first for medical help, then 100 for police. If the accident is on a National Highway, also call NHAI at 1033."},
    {"keys":["rti","right to information","transparency","file rti","information act","public information"],
     "topic":"rti",
     "answer":"How to file an RTI for road-related data:\n\n1. Visit **rtionline.gov.in**\n2. Select the relevant department (MoRTH for NH, State PWD for SH/MDR)\n3. Ask for: Contractor details, sanctioned amount, expenditure breakdown, quality inspection reports, maintenance records\n4. Pay the fee: Rs 10 (online payment)\n5. You should receive a response within 30 days\n\nOur Anomaly Detector can help identify which specific roads need RTI investigation by flagging spending-quality mismatches."},
    {"keys":["severity","critical","urgent","priority","sla","timeline","resolution time","how long"],
     "topic":"severity",
     "answer":"Our AI classifies road complaint severity into 4 levels:\n\n**Critical** - SLA: 48 hours (e.g., large potholes near schools/hospitals, road collapse)\n**High** - SLA: 7 days (e.g., significant waterlogging, missing signage on busy roads)\n**Medium** - SLA: 14 days (e.g., moderate cracks, faded markings)\n**Low** - SLA: 30 days (e.g., minor surface damage, small debris)\n\nFactors that increase severity: proximity to schools/hospitals, affected area size, number of citizen reports, and time since last repair."},
    {"keys":["lifecycle","lifespan","how long will road last","durability","prediction","failure","when will road break"],
     "topic":"lifecycle",
     "answer":"Our Road Lifecycle Predictor estimates remaining useful life based on:\n\n**Surface Material** - Concrete lasts longest (~10 years), followed by Bitumen (~7 years), then Gravel (~3 years)\n**Traffic Load** - Heavy traffic reduces lifespan significantly\n**Rainfall** - High rainfall areas see faster degradation\n**Construction Quality** - Measured by spend per km and contractor grade\n**Age** - Older roads naturally degrade faster\n\nThe model outputs months until the road likely needs repair, with urgency levels from LOW to CRITICAL."},
    {"keys":["hello","hi","hey","help","what can you do","start","namaste","good morning","good evening","greetings"],
     "topic":"greeting",
     "answer":"Welcome to **RoadWatch AI**! I'm your road safety assistant. Here's what I can help you with:\n\n1. **Find road authorities** - Who's responsible for maintaining a specific road?\n2. **Budget transparency** - Track and verify government road spending\n3. **Report defects** - File complaints with automatic severity classification\n4. **Contractor accountability** - Check contractor grades and performance\n5. **Emergency contacts** - Quick access to all relevant helplines\n6. **PMGSY rules** - 5-year maintenance obligations and contractor liability\n7. **RTI guidance** - How to file RTI for road data\n\nJust ask me anything about roads, and I'll do my best to help! I also understand your GPS location if you've enabled it."},
    {"keys":["how to use","guide","tutorial","steps","instructions","navigate","manual"],
     "topic":"guide",
     "answer":"Here's a quick guide to using RoadWatch:\n\n**Budget Anomaly Tab** - Enter road spending and quality data to detect potential fund misuse\n**Severity Tab** - Classify how urgent a road issue is (Low/Medium/High/Critical)\n**Lifecycle Tab** - Predict how many months a road has before it needs repair\n**File Complaint** - Submit a road complaint that gets auto-routed to the right authority\n**Road Data** - View PMGSY road data and contractor accountability index\n**Map & GPS** - Interactive map with satellite view and road identification\n**AI Assistant** - That's me! Ask me anything about roads.\n\nFor the best experience, enable GPS so I can provide location-specific information."},
]

# ── Build TF-IDF Semantic Index ──
_corpus = []
_corpus_map = []
for _i, _entry in enumerate(KNOWLEDGE):
    _doc = " ".join(_entry["keys"]) + " " + _entry.get("topic", "") + " " + _entry["answer"][:300]
    _corpus.append(_doc)
    _corpus_map.append(_i)

_tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
_tfidf_matrix = _tfidf.fit_transform(_corpus)

def _semantic_search(query, threshold=0.08):
    q_vec = _tfidf.transform([query])
    sims = cosine_similarity(q_vec, _tfidf_matrix)[0]
    best_idx = int(np.argmax(sims))
    best_score = float(sims[best_idx])
    if best_score < threshold:
        return None
    return KNOWLEDGE[_corpus_map[best_idx]]

_pipe = None
_load_lock = threading.Lock()
_conv_memory = defaultdict(list)

def _get_pipeline():
    global _pipe
    if _pipe is None:
        with _load_lock:
            if _pipe is None:
                print("Loading local LLM (HuggingFaceTB/SmolLM2-360M-Instruct)...")
                try:
                    from transformers import pipeline
                    _pipe = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct", device="cpu")
                    print("LLM loaded successfully!")
                except Exception as e:
                    print(f"Failed to load LLM: {e}")
                    raise
    return _pipe

def smart_chat(msg, context=None, session_id="default", authority_map=None):
    """Main chat entry point. Returns a natural response guided strictly by TF-IDF retrieval."""
    try:
        pipe = _get_pipeline()
    except Exception as e:
        return f"Error loading AI model: {str(e)}"
    
    # 1. Retrieve the most relevant information using TF-IDF
    matched_entry = _semantic_search(msg)
    
    # 2. Extract Context Information
    loc_info = ""
    if context and context.get("road"):
        road = context.get("road", "Unknown")
        rtype = context.get("road_type", "Unknown")
        district = context.get("district", "Unknown")
        state = context.get("state", "Unknown")
        
        loc_info = f"The user is at: {road}, {district}, {state}. Road Type: {rtype}. "
        if authority_map:
            auth = authority_map.get(rtype, {})
            if auth:
                loc_info += f"Authority: {auth.get('authority', 'N/A')}. Helpline: {auth.get('helpline', 'N/A')}."

    # 3. Create a STRICT prompt based on retrieval
    if matched_entry:
        system_msg = (
            "You are the RoadWatch AI Assistant. "
            "Your job is to answer the user's query using ONLY the provided FACTUAL DATA below. "
            "Simplify the data and tailor it to their question. Be conversational but DO NOT make up new facts or go off-topic.\n\n"
            f"FACTUAL DATA to base your answer on:\n{matched_entry['answer']}"
        )
    else:
        system_msg = (
            "You are the RoadWatch AI Assistant. The user asked a query that is not in your database. "
            "Politely explain that you don't have data on that. "
            "Briefly explain how they can use the webapp instead (e.g., they can check the Budget Anomaly Tab, Severity Tab, Lifecycle Tab, or File Complaint)."
        )

    if loc_info:
        system_msg += f"\n\nContext about user's current location: {loc_info}"

    # Maintain a small conversation history
    history = _conv_memory[session_id]
    history.append({"role": "user", "content": msg})
    
    # Keep only last 2 turns to keep context very focused and prevent hallucination drift
    if len(history) > 2:
        history = history[-2:]

    # Construct messages array
    messages = [{"role": "system", "content": system_msg}] + history

    try:
        # Generate response using transformers
        result = pipe(
            messages, 
            max_new_tokens=150, 
            do_sample=True, 
            temperature=0.3, # Low temp prevents hallucination
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=pipe.tokenizer.eos_token_id
        )
        
        # Extract the assistant's reply
        generated = result[0]['generated_text']
        reply = generated[-1]['content'] if isinstance(generated, list) else generated
        
        # Save assistant reply to history
        history.append({"role": "assistant", "content": reply})
        _conv_memory[session_id] = history
        return reply
    except Exception as e:
        print(f"LLM Error: {e}")
        # Remove the failed user message from history
        if _conv_memory[session_id] and _conv_memory[session_id][-1]["role"] == "user":
            _conv_memory[session_id].pop()
        return "I'm sorry, my local language model encountered an error. Could you try asking again?"

