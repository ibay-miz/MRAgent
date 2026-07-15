from duckduckgo_search import DDGS
from agent.state import ReconstructionState

def search_cues(query: str, graph, state: ReconstructionState, **kwargs) -> str:
    cues = graph.search_cues(query)
    if not cues:
        return f"No relevant cues found for the concept: '{query}'."
    for cue in cues:
        state.active_set.cues[cue['id']] = cue
    return f"Found and added {len(cues)} cues conceptually related to '{query}'."

def expand_cue_to_tags(cue_id: str, graph, state: ReconstructionState, **kwargs) -> str:
    if cue_id not in state.active_set.cues:
        # Fallback if the agent tries to expand a cue it hasn't loaded yet
        cues = graph.search_cues(cue_id) 
        if cues:
            cue_id = cues[0]['id']
        else:
            return f"Error: Cue '{cue_id}' not found in the graph."
            
    tags = graph.get_tags_for_cue(cue_id)
    state.active_set.tags.update(tags)
    return f"Expanded cue '{cue_id}' and found {len(tags)} connected tags."

def fetch_content_by_tag(tag: str, graph, state: ReconstructionState, **kwargs) -> str:
    facts = graph.get_facts_by_tag(tag)
    for fact in facts:
        state.active_set.content[fact['id']] = fact
    return f"Fetched {len(facts)} content items for tag '{tag}'."

def web_search(query: str, state: ReconstructionState, **kwargs) -> str:
    print(f"\n   🌍 [Web Search] Searching the internet for: '{query}'")
    try:
        results = DDGS().text(query, max_results=3)
        if not results:
             return "No results found on the internet."
        
        search_summary = "\n".join([f"- {res['title']}: {res['body']}" for res in results])
        
        if not state.final_answer:
            state.final_answer = []
        state.final_answer.append(f"Web Search Results for '{query}':\n{search_summary}")
        
        return f"Successfully retrieved 3 web results for '{query}'."
    except Exception as e:
         return f"Web search failed: {str(e)}"

def finish(state: ReconstructionState, **kwargs) -> str:
    state.is_finished = True
    if not state.final_answer:
        content_texts = [f.get('text', str(f)) if isinstance(f, dict) else str(f) for f in state.active_set.content.values()]
        state.final_answer = content_texts
    return "Finished graph traversal."