import streamlit as st
import os
import json
import re
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client
import time
import requests
from bs4 import BeautifulSoup

# --- NEW IMPORT FOR WEB SEARCH ---
from duckduckgo_search import DDGS

# --- LANGGRAPH & AI IMPORTS ---
from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

# --- 1. SETUP & CONFIG ---
# --- 1. SETUP & CONFIG ---
st.set_page_config(page_title="ChefAI CRM", layout="wide", page_icon="🍳")
load_dotenv()

# Helper to find keys in either .env (Local) or Secrets (Cloud)
def get_secret(key):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except st.errors.StreamlitSecretNotFoundError:
        pass
    if key in os.environ:
        return os.environ[key]
    return None

SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")
OPENROUTER_API_KEY = get_secret("OPENROUTER_API_KEY")
OPENROUTER_MODEL = get_secret("OPENROUTER_MODEL") or "openai/gpt-4o-mini"
SITE_URL = get_secret("SITE_URL") or "https://christopherneale.dev"

if not SUPABASE_URL or not SUPABASE_KEY or not OPENROUTER_API_KEY:
    st.error("Missing credentials. Please ensure SUPABASE_URL, SUPABASE_KEY, and OPENROUTER_API_KEY are set in .env (local) or Streamlit Secrets (cloud).")
    st.stop()

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# OpenRouter (OpenAI-compatible) chat model
llm = ChatOpenAI(
    model=OPENROUTER_MODEL,
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    temperature=0.7,
    max_retries=3,
    timeout=60,
    default_headers={
        "HTTP-Referer": SITE_URL,
        "X-Title": "ChefAI CRM",
    },
)

# --- 2. DATABASE FUNCTIONS ---

def save_recipe_to_db(recipe_data):
    # 1. Check Login
    if "user" not in st.session_state or not st.session_state.user:
        st.error("You must be logged in to save recipes.")
        return False

    # 2. Prepare Data
    user_id = st.session_state.user.id
    ingredients_json = json.dumps(recipe_data.get('ingredients', []))
    
    data = {
        "user_id": user_id,
        "recipe_name": recipe_data.get('name', 'Untitled Recipe'),
        "ingredients": ingredients_json,
        "instructions": recipe_data.get('instructions', ''),
        "cost": recipe_data.get('cost', 'Unknown'),
        "tags": [] 
    }
    
    # 3. Insert and Return Status
    try:
        supabase.table("saved_recipes").insert(data).execute()
        return True # <--- Return True on success
    except Exception as e:
        st.error(f"Database Error: {e}")
        return False

def get_saved_recipes():
    if "user" in st.session_state and st.session_state.user:
        try:
            res = supabase.table("saved_recipes").select("*").eq("user_id", st.session_state.user.id).order("created_at", desc=True).execute()
            return res.data
        except Exception as e:
            return []
    return []

def update_recipe_tags(recipe_id, new_tags):
    if "user" in st.session_state:
        try:
            clean_tags = list(set(new_tags))
            supabase.table("saved_recipes").update({"tags": clean_tags}).eq("id", recipe_id).execute()
            return True
        except Exception as e:
            st.error(f"Tag Update failed: {e}")
            return False

def update_recipe_content(recipe_id, new_ingredients_list, new_instructions):
    if "user" in st.session_state:
        try:
            ing_json = json.dumps(new_ingredients_list)
            supabase.table("saved_recipes").update({
                "ingredients": ing_json,
                "instructions": new_instructions
            }).eq("id", recipe_id).execute()
            return True
        except Exception as e:
            st.error(f"Content Update failed: {e}")
            return False

def delete_recipe(recipe_id):
    if "user" in st.session_state:
        supabase.table("saved_recipes").delete().eq("id", recipe_id).execute()

# --- 3. STATE DEFINITION ---
class MealState(TypedDict):
    history: list 
    allergies: Optional[str]
    diet: Optional[str]
    dislikes: Optional[str]
    specific_craving: Optional[str]
    prep_time: Optional[str]
    budget: Optional[str]
    generated_options: Optional[List[dict]]
    session_suggested: Optional[List[str]] 
    current_step: str 
    flow_complete: bool

def determine_next_step(state: MealState):
    step = state.get("current_step")
    
    if not state.get("history"): return "ask_allergies"
    
    last_msg = state["history"][-1].content.lower()

    if state.get("flow_complete"):
        triggers = ["more", "new", "different", "another", "recipes"]
        if any(t in last_msg for t in triggers):
            return "generate_recipes"
        return "respond_to_chat"
    
    if not state.get("allergies"): return "ask_allergies"
    if not state.get("diet"): return "ask_diet"
    if not state.get("dislikes"): return "ask_dislikes"
    if not state.get("specific_craving"): return "ask_specific_craving"
    if not state.get("prep_time"): return "ask_prep_time"
    if not state.get("budget"): return "ask_budget"
    
    if step == "ask_budget": return "generate_recipes"
    if step == "select_recipes": return "save_selection"
    
    return "respond_to_chat"

# --- HELPER FUNCTIONS ---
def extract_data(user_input: str, data_goal: str):
    prompt = f"EXTRACT '{data_goal}' FROM: '{user_input}'. Return ONLY the value. If none, return 'None'."
    return llm.invoke(prompt).content.strip()

def clean_json_string(s):
    s = s.replace("```json", "").replace("```", "").strip()
    match = re.search(r'\[.*\]', s, re.DOTALL)
    if match: return match.group(0)
    return s

def generate_consolidated_list(ingredients_list):
    prompt = f"""
    You are a kitchen assistant. Consolidate this list of ingredients into a single Shopping List sorted by category (Produce, Meat, etc).
    Combine duplicates (e.g. "2 onions" + "1 onion" = "3 onions").
    
    Ingredients: {ingredients_list}
    
    Return ONLY the clean list.
    """
    return llm.invoke(prompt).content

def search_web_recipes(query):
    try:
        results = DDGS().text(query, max_results=4)
        return "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    except Exception as e:
        return ""

def import_recipe_from_url(url):
    """Scrapes a URL looking for JSON-LD (Search Engine Data) first, then falls back to text."""
    try:
        # 1. Mimic a real browser (Helps avoid 403 Blocks)
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5'
        }
        
        response = requests.get(url, headers=headers, timeout=15)
        
        # Check for blocking
        if response.status_code == 403:
            st.error("🚫 Access Denied: This website blocks automated scrapers. Try a different site.")
            return None
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # --- STRATEGY 1: The "Gold Standard" (JSON-LD) ---
        # Look for the hidden SEO data that contains the clean recipe
        json_ld_scripts = soup.find_all('script', type='application/ld+json')
        extracted_data = ""
        
        if json_ld_scripts:
            # Join all JSON-LD scripts found (sometimes split across tags)
            for script in json_ld_scripts:
                if script.string:
                    extracted_data += script.string + "\n"
            
            # Context for AI: "I found structured data"
            context_type = "JSON-LD STRUCTURED DATA"
        
        # --- STRATEGY 2: Fallback to Text ---
        if not extracted_data or len(extracted_data) < 50:
            # Clean up the HTML first
            for script in soup(["script", "style", "nav", "footer", "header", "aside"]):
                script.decompose()
            extracted_data = soup.get_text(separator=' ', strip=True)[:20000]
            context_type = "RAW WEBPAGE TEXT"

        # 3. AI Parsing (Now with better data)
        prompt = f"""
        You are a Data Extraction Robot.
        SOURCE TYPE: {context_type}
        
        RAW CONTENT:
        {extracted_data[:25000]} 
        
        TASK:
        Locate the recipe in the content above and extract it into this JSON format.
        - name: String (Title)
        - ingredients: List of Strings (e.g. "1 cup flour")
        - instructions: String (Full cooking steps combined)
        - cost: String (Estimate cost per serving, e.g. "$3.00", or "Unknown")
        
        RULES:
        1. If multiple recipes exist, pick the MAIN one matching the page title.
        2. If input is JSON-LD, prioritize the fields "@type": "Recipe".
        3. Clean up HTML tags (like &nbsp;) from the output.
        
        OUTPUT JSON ONLY.
        """
        
        response = llm.invoke(prompt).content
        recipe_data = json.loads(clean_json_string(response))
        
        # Robust Type Checking
        if isinstance(recipe_data, list):
            return recipe_data[0] if recipe_data else None
        if isinstance(recipe_data, dict):
            return recipe_data
            
        return None
        
    except Exception as e:
        st.error(f"Error importing recipe: {str(e)}")
        return None
    
# --- NODE FUNCTIONS ---
def ask_allergies(state):
    return {"current_step": "ask_allergies", "history": [AIMessage(content="Welcome! 🍳 Let's discover some new meals. Do you have any allergies? (e.g., Peanuts, Shellfish)")]}

def ask_diet(state):
    return {"current_step": "ask_diet", "history": [AIMessage(content="Do you follow a specific diet? (e.g., Low FODMAP, Keto, Vegan, or None)")]}

def ask_dislikes(state):
    return {"current_step": "ask_dislikes", "history": [AIMessage(content="Any ingredients you dislike or want to avoid? (e.g., No mushrooms, no kale)")]}

def ask_specific_craving(state):
    msg = "Are you in the mood for anything specific? (e.g., 'Italian', 'Risotto', 'Fish', or just say 'Surprise me')"
    return {"current_step": "ask_specific_craving", "history": [AIMessage(content=msg)]}

def ask_prep_time(state):
    return {"current_step": "ask_prep_time", "history": [AIMessage(content="How involved do you want the recipes to be? (e.g., Quick 30 min meals, or elaborate cooking?)")]}

def ask_budget(state):
    return {"current_step": "ask_budget", "history": [AIMessage(content="What is your budget goal per meal? (e.g., Under $10)")]}

def generate_recipes(state):
    time.sleep(1) 
    
    saved_recipes = get_saved_recipes()
    saved_names = [r['recipe_name'] for r in saved_recipes]
    session_names = state.get('session_suggested', []) or []
    exclusions = list(set(saved_names + session_names))
    
    craving = state.get('specific_craving')
    if craving and craving.lower() != "none":
        search_query = f"best popular {craving} recipes {state.get('diet')} no {state.get('dislikes')}"
    else:
        search_query = f"best popular recipes {state.get('diet')} {state.get('prep_time')} no {state.get('dislikes')}"
    
    web_results = search_web_recipes(search_query)
    
    recent_history = saved_recipes[:10] 
    history_context = []
    for r in recent_history:
        history_context.append(f"- {r['recipe_name']}")
    history_str = "\n".join(history_context) if history_context else "No saved recipes yet."

    prompt = f"""
    You are a culinary expert. Your goal is to suggest 3 DISTINCT, HIGH-QUALITY recipes.
    
    USER CONSTRAINTS:
    - Specific Request: {state.get('specific_craving')}
    - Allergies: {state.get('allergies')}
    - Diet: {state.get('diet')}
    - Dislikes: {state.get('dislikes')}
    - Prep Time: {state.get('prep_time')}
    - Budget: {state.get('budget')}
    
    WEB INSPIRATION:
    {web_results}
    
    TASTE PROFILE (Saved Favorites):
    {history_str}
    
    INSTRUCTIONS:
    1. Prioritize Specific Requests if present.
    2. Use Web Inspiration for realism.
    3. Avoid Exclusions: {exclusions}
    4. Provide 3 distinct options.
    
    OUTPUT FORMAT: Return a valid JSON list.
    [
        {{
            "name": "Recipe Name",
            "ingredients": ["1 cup rice", "200g chicken breast"],
            "instructions": "Full detailed step-by-step instructions.",
            "cost": "$X.XX"
        }}
    ]
    """
    response = llm.invoke(prompt).content
    try:
        recipes = json.loads(clean_json_string(response))
        new_names = [r['name'] for r in recipes]
        updated_session = session_names + new_names
    except:
        recipes = []
        updated_session = session_names
    
    msg_text = "I've scoured the web and your history to find 3 fresh ideas! \n\n**Which ones should we save to your Cookbook?** (e.g., '1 and 3', or 'All')"
    
    return {
        "generated_options": recipes, 
        "session_suggested": updated_session, 
        "current_step": "select_recipes", 
        "flow_complete": False,
        "history": [AIMessage(content=msg_text)]
    }

def save_selection(state):
    last_msg = state['history'][-1].content
    options = state.get('generated_options', [])
    
    selection_prompt = f"""
    User Request: "{last_msg}"
    Available Options: {[r['name'] for r in options]}
    TASK: Return a JSON LIST of the *exact names* of the recipes the user wants.
    """
    try:
        res = llm.invoke(selection_prompt).content
        selected_names = json.loads(clean_json_string(res))
        selected = [r for r in options if r['name'] in selected_names]
    except:
        selected = options 
    
    saved_count = 0
    if "user" in st.session_state:
        for r in selected:
            save_recipe_to_db(r)
            saved_count += 1
    
    if saved_count == 0:
        return {"history": [AIMessage(content="I didn't catch which ones to save. Try saying 'Save number 1' or 'Save all'.")]}

    msg = f"**Success!** I've added {saved_count} recipes to your **Cookbook CRM**. \n\nYou can head over to the Cookbook tab to build your shopping list, or ask me for more recipes here!"
    
    return {"flow_complete": True, "current_step": "complete", "history": [AIMessage(content=msg)]}

def respond_to_chat(state):
    last_msg = state["history"][-1].content
    profile_context = f"User Profile: Allergies: {state.get('allergies')}, Diet: {state.get('diet')}, Dislikes: {state.get('dislikes')}"
    res = llm.invoke(f"{profile_context}\n\nUser: {last_msg}").content
    return {"history": [AIMessage(content=res)]}

# --- GRAPH BUILD ---
workflow = StateGraph(MealState)
nodes = ["ask_allergies", "ask_diet", "ask_dislikes", "ask_specific_craving", "ask_prep_time", "ask_budget", "generate_recipes", "save_selection", "respond_to_chat"]
for node in nodes: workflow.add_node(node, globals()[node])
workflow.set_conditional_entry_point(determine_next_step, {n: n for n in nodes})
workflow.add_edge("ask_allergies", END)
workflow.add_edge("ask_diet", END)
workflow.add_edge("ask_dislikes", END)
workflow.add_edge("ask_specific_craving", END) 
workflow.add_edge("ask_prep_time", END)
workflow.add_edge("ask_budget", END) 
workflow.add_edge("generate_recipes", END)
workflow.add_edge("save_selection", END)
workflow.add_edge("respond_to_chat", END)
app_graph = workflow.compile()

# --- 4. UI PAGES ---

def render_sidebar():
    with st.sidebar:
        st.markdown("## 👨‍🍳 ChefAI")
        if "user" not in st.session_state:
            st.info("Please Log In.")
            tab_login, tab_signup = st.tabs(["🔐 Log In", "📝 Sign Up"])
            with tab_login:
                with st.form("login_form"):
                    email = st.text_input("Email", key="l_email")
                    pwd = st.text_input("Password", type="password", key="l_pwd")
                    if st.form_submit_button("Log In", use_container_width=True):
                        try:
                            res = supabase.auth.sign_in_with_password({"email": email, "password": pwd})
                            st.session_state.user = res.user
                            st.rerun()
                        except Exception as e:
                            st.error(f"Login failed: {str(e)}")
            with tab_signup:
                with st.form("signup_form"):
                    email = st.text_input("Email", key="s_email")
                    pwd = st.text_input("Password", type="password", key="s_pwd")
                    if st.form_submit_button("Create Account", use_container_width=True):
                        try:
                            res = supabase.auth.sign_up({"email": email, "password": pwd})
                            st.session_state.user = res.user
                            st.success("Account created! Logged in.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Sign up failed: {str(e)}")
        else:
            st.success(f"👤 {st.session_state.user.email}")
            if st.button("Sign Out", use_container_width=True):
                supabase.auth.sign_out()
                del st.session_state.user
                if "messages" in st.session_state: del st.session_state.messages
                st.rerun()
            st.divider()
            st.markdown("### 🧭 Navigation")
            page = st.radio("Go to:", ["💬 Chat Planner", "📚 Cookbook CRM"], label_visibility="collapsed")
            st.session_state.current_page = page

# --- COOKBOOK CRM PAGE ---
def saved_recipes_page():
    st.title("📚 Cookbook CRM")
    
    recipes = get_saved_recipes()
    
# --- IMPORT FROM URL SECTION ---
    with st.expander("🌐 Import Recipe from URL", expanded=False):
        url_to_import = st.text_input("Paste Recipe URL:", placeholder="https://www.allrecipes.com/recipe/...")
        
        if st.button("Import Recipe"):
            if url_to_import:
                with st.spinner("Fetching and Parsing Recipe..."):
                    new_recipe = import_recipe_from_url(url_to_import)
                    
                    if new_recipe:
                        # Check if save was successful
                        if save_recipe_to_db(new_recipe):
                            # SUCCESS: Show a Toast notification (Pop-up)
                            st.toast(f"✅ Saved: {new_recipe.get('name')}", icon="🎉")
                            time.sleep(1) # Brief pause to ensure toast renders
                            st.rerun()
                        else:
                            st.error("Failed to save to database. Check the logs above.")
                    else:
                        st.warning("Could not extract recipe. The AI couldn't find structured ingredients/steps in that link.")

    if not recipes:
        st.info("No saved recipes yet — generate one in Chat Planner and save it, or import one from a URL above.")
        return

    df = pd.DataFrame(recipes)
    df['Date'] = pd.to_datetime(df['created_at']).dt.strftime('%Y-%m-%d')
    df['tags'] = df['tags'].apply(lambda x: x if isinstance(x, list) else [])

    with st.expander("🛒 Shopping List Builder", expanded=False):
        st.write("Select recipes to generate a grocery list.")
        selected_for_shop = st.multiselect("Select Recipes:", options=df['recipe_name'].tolist(), placeholder="Choose recipes...")
        
        if st.button("Generate Shopping List", type="primary"):
            if selected_for_shop:
                with st.spinner("Consolidating ingredients..."):
                    shop_ingredients = []
                    for name in selected_for_shop:
                        rec = next(r for r in recipes if r['recipe_name'] == name)
                        ing = json.loads(rec['ingredients']) if isinstance(rec['ingredients'], str) else rec['ingredients']
                        shop_ingredients.extend(ing)
                    
                    final_shop_list = generate_consolidated_list(shop_ingredients)
                    st.markdown("### 📝 Your Custom Shopping List")
                    st.markdown(final_shop_list)
            else:
                st.warning("Please select at least one recipe.")

    st.divider()

    col1, col2 = st.columns([2, 1])
    with col1:
        search_term = st.text_input("🔍 Search Recipes", placeholder="Search by name...")
    with col2:
        all_tags = sorted(list(set([t for r in recipes for t in (r['tags'] or [])])))
        filter_tags = st.multiselect("🏷️ Filter by Tags", options=all_tags)

    filtered_df = df.copy()
    if search_term: filtered_df = filtered_df[filtered_df['recipe_name'].str.contains(search_term, case=False, na=False)]
    if filter_tags: filtered_df = filtered_df[filtered_df['tags'].apply(lambda x: any(t in x for t in filter_tags))]

    st.markdown("### 📋 Recipes")
    st.caption("Click a row to view details.")
    
    selection = st.dataframe(
        filtered_df[['recipe_name', 'cost', 'tags', 'Date']],
        column_config={"recipe_name": "Recipe", "tags": st.column_config.ListColumn("Tags")},
        use_container_width=True, 
        hide_index=True,
        on_select="rerun", 
        selection_mode="single-row"
    )

    if len(selection.selection.rows) > 0:
        selected_idx = selection.selection.rows[0]
        selected_row_data = filtered_df.iloc[selected_idx]
        selected_recipe = next((r for r in recipes if r['recipe_name'] == selected_row_data['recipe_name']), None)

        if selected_recipe:
            st.divider()
            
            if "edit_mode" not in st.session_state: st.session_state.edit_mode = False
            if "editing_id" not in st.session_state: st.session_state.editing_id = None
            
            if st.session_state.editing_id != selected_recipe['id']:
                st.session_state.edit_mode = False
                st.session_state.editing_id = selected_recipe['id']

            if not st.session_state.edit_mode:
                st.subheader(f"🍽️ {selected_recipe['recipe_name']}")
                
                col_view_1, col_view_2 = st.columns([3, 1])
                
                with col_view_1:
                    st.markdown(f"**Cost:** {selected_recipe['cost']}")
                    st.markdown("**Ingredients:**")
                    try:
                        ing_list = json.loads(selected_recipe['ingredients']) if isinstance(selected_recipe['ingredients'], str) else selected_recipe['ingredients']
                        st.write(", ".join(ing_list))
                    except:
                        st.write(selected_recipe['ingredients'])
                    
                    st.markdown("**Instructions:**")
                    st.write(selected_recipe['instructions'])
                
                with col_view_2:
                    st.info("Actions")
                    if st.button("✏️ Edit Recipe", use_container_width=True):
                        st.session_state.edit_mode = True
                        st.rerun()

            else:
                st.subheader(f"✏️ Editing: {selected_recipe['recipe_name']}")
                
                tab_content, tab_tags = st.tabs(["📝 Content", "🏷️ Settings"])
                
                with tab_content:
                    try:
                        current_ing_list = json.loads(selected_recipe['ingredients']) if isinstance(selected_recipe['ingredients'], str) else selected_recipe['ingredients']
                        current_ing_text = "\n".join(current_ing_list)
                    except:
                        current_ing_text = str(selected_recipe['ingredients'])
                    
                    c1, c2 = st.columns(2)
                    with c1:
                        new_ing_text = st.text_area("Ingredients (One per line)", value=current_ing_text, height=300)
                    with c2:
                        new_inst_text = st.text_area("Instructions", value=selected_recipe['instructions'], height=300)
                    
                    col_save, col_cancel = st.columns([1, 4])
                    with col_save:
                        if st.button("💾 Save Changes", type="primary"):
                            updated_ing_list = [line.strip() for line in new_ing_text.split('\n') if line.strip()]
                            if update_recipe_content(selected_recipe['id'], updated_ing_list, new_inst_text):
                                st.toast("Recipe updated!")
                                st.session_state.edit_mode = False 
                                st.rerun()
                    with col_cancel:
                        if st.button("Cancel"):
                            st.session_state.edit_mode = False
                            st.rerun()

                with tab_tags:
                    st.info("🏷️ **Manage Tags**")
                    current_tags = selected_recipe.get('tags') or []
                    selected_existing = st.multiselect("Existing Tags:", options=all_tags, default=[t for t in current_tags if t in all_tags])
                    custom_tags_input = st.text_input("Add New Tags (comma separated):", placeholder="e.g. Summer, Grill")
                    
                    if st.button("💾 Update Tags"):
                        new_customs = [t.strip() for t in custom_tags_input.split(",") if t.strip()]
                        final_tags = list(set(selected_existing + new_customs))
                        if update_recipe_tags(selected_recipe['id'], final_tags):
                            st.toast("Tags updated!")
                            st.rerun()
                    
                    st.divider()
                    st.error("Danger Zone")
                    if st.button("🗑️ Delete Recipe", type="primary"):
                        delete_recipe(selected_recipe['id'])
                        st.rerun()

def chat_page():
    st.title("👨‍🍳 ChefAI Planner")
    if st.sidebar.button("🔄 Restart Chat"):
        del st.session_state.graph_state
        del st.session_state.messages
        st.rerun()

    if "messages" not in st.session_state: st.session_state.messages = []
    if "graph_state" not in st.session_state:
        st.session_state.graph_state = {
            "history": [], "allergies": None, "diet": None, "dislikes": None, 
            "specific_craving": None, "prep_time": None, "budget": None, 
            "generated_options": None, "session_suggested": [], 
            "current_step": "init", "flow_complete": False
        }
        out = app_graph.invoke(st.session_state.graph_state)
        st.session_state.graph_state.update(out)
        st.session_state.messages.append({"role": "assistant", "content": out["history"][0].content, "type": "text"})

    for m in st.session_state.messages:
        if m.get("type") == "recipe_card":
            with st.chat_message("assistant"):
                st.markdown(m["content"])
                recipes = m.get("data", [])
                for r in recipes:
                    with st.expander(f"📖 {r['name']} - {r['cost']}"):
                        st.write(f"**Ingredients:** {', '.join(r['ingredients'])}")
                        st.write("**Instructions:**")
                        st.write(r['instructions'])
        else:
            with st.chat_message(m["role"]): st.markdown(m["content"])

    if user_input := st.chat_input("Type here..."):
        st.session_state.messages.append({"role": "user", "content": user_input, "type": "text"})
        with st.chat_message("user"): st.write(user_input)

        step = st.session_state.graph_state.get("current_step")
        
        time.sleep(1)
        
        if step == "ask_allergies": st.session_state.graph_state["allergies"] = extract_data(user_input, "Allergies")
        elif step == "ask_diet": st.session_state.graph_state["diet"] = extract_data(user_input, "Diet")
        elif step == "ask_dislikes": st.session_state.graph_state["dislikes"] = extract_data(user_input, "Dislikes")
        elif step == "ask_specific_craving": st.session_state.graph_state["specific_craving"] = extract_data(user_input, "Specific Craving or Cuisine")
        elif step == "ask_prep_time": st.session_state.graph_state["prep_time"] = extract_data(user_input, "Prep Time")
        elif step == "ask_budget": st.session_state.graph_state["budget"] = extract_data(user_input, "Budget")

        st.session_state.graph_state["history"].append(HumanMessage(content=user_input))

        with st.spinner("ChefAI is searching the web for fresh ideas..."):
            out = app_graph.invoke(st.session_state.graph_state)
            st.session_state.graph_state.update(out)

        bot_msg = out["history"][-1].content
        new_step = st.session_state.graph_state.get("current_step")
        
        if new_step == "select_recipes":
            st.session_state.messages.append({
                "role": "assistant", "content": bot_msg, 
                "type": "recipe_card", "data": st.session_state.graph_state["generated_options"]
            })
            st.rerun()
        else:
            st.session_state.messages.append({"role": "assistant", "content": bot_msg, "type": "text"})
            with st.chat_message("assistant"): st.markdown(bot_msg)

def main():
    render_sidebar()
    current_page = st.session_state.get("current_page", "💬 Chat Planner")
    if current_page == "📚 Cookbook CRM": saved_recipes_page()
    else: chat_page()

if __name__ == "__main__":
    main()