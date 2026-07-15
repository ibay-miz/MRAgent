import chromadb
from dataclasses import dataclass, asdict
from typing import List, Dict, Set, Union

@dataclass(frozen=True)
class Cue:
    """A specific detail extracted from the immediate conversation (The Starting Point)."""
    id: str
    text: str
    turn_id: int

@dataclass(frozen=True)
class Episode:
    """Raw conversational memory."""
    id: str
    text: str
    turn_id: int

@dataclass(frozen=True)
class Fact:
    """Synthesized truth over time."""
    id: str
    text: str

Content = Union[Episode, Fact]

class MemoryGraph:
    def __init__(self):
        print("🧠 Initializing ChromaDB Vector Store...")
        # 1. Initialize local Vector DB (Ephemeral for now, wipes on exit)
        self.chroma_client = chromadb.Client()
        
        # 2. Create a collection (table) for our Cues.
        # ChromaDB automatically handles turning text into vector embeddings!
        self.cue_collection = self.chroma_client.create_collection(name="cues")
        
        # --- Nodes ---
        self.cues: Dict[str, Cue] = {}
        self.tags: Set[str] = set()
        self.content: Dict[str, Content] = {}

        # --- Edges (The Links) ---
        self.cue_to_tags: Dict[str, Set[str]] = {}
        self.tag_to_content: Dict[str, Set[str]] = {}

    def add_cue(self, cue: Cue):
        # Save to our Python dict for instant exact lookups
        self.cues[cue.id] = cue
        
        # Save to ChromaDB for semantic search
        self.cue_collection.add(
            documents=[cue.text],
            metadatas=[{"turn_id": cue.turn_id}],
            ids=[cue.id]
        )
        
        if cue.id not in self.cue_to_tags:
            self.cue_to_tags[cue.id] = set()

    def add_content(self, content_item: Content):
        self.content[content_item.id] = content_item

    def link_cue_to_tag(self, cue_id: str, tag: str):
        self.tags.add(tag)
        if cue_id in self.cues:
            self.cue_to_tags[cue_id].add(tag)
            
    def link_tag_to_content(self, tag: str, content_id: str):
        self.tags.add(tag)
        if tag not in self.tag_to_content:
            self.tag_to_content[tag] = set()
        if content_id in self.content:
            self.tag_to_content[tag].add(content_id)
            
    def semantic_search_cues(self, query_text: str, n_results: int = 2) -> List[Cue]:
        """Searches the vector database for cues that match the MEANING of the query."""
        if self.cue_collection.count() == 0:
            return []
            
        # This one line compares the math of the user's query against all stored cues
        results = self.cue_collection.query(
            query_texts=[query_text],
            n_results=min(n_results, self.cue_collection.count())
        )
        
        found_cues = []
        if results['ids'] and len(results['ids']) > 0:
            for cue_id in results['ids'][0]:
                found_cues.append(self.cues[cue_id])
                
        return found_cues

    def get_tags_for_cue(self, cue_id: str) -> List[str]:
        """Retrieves all tags connected to a specific cue."""
        if cue_id in self.cue_to_tags:
            return list(self.cue_to_tags[cue_id])
        return []

    def get_facts_by_tag(self, tag: str) -> List[dict]:
        """Retrieves all factual content linked to a tag."""
        found_facts = []
        if tag in self.tag_to_content:
            for content_id in self.tag_to_content[tag]:
                if content_id in self.content:
                    # Convert the dataclass to a dict so tools.py can read fact['id'] safely
                    found_facts.append(asdict(self.content[content_id]))
        return found_facts