class ActiveSet:
    def __init__(self):
        self.cues = {}       
        self.tags = set()    
        self.content = {}    

class ReconstructionState:
    def __init__(self, original_query: str):
        self.original_query = original_query
        self.step_count = 0
        self.max_steps = 8
        self.is_finished = False
        self.active_set = ActiveSet()
        self.final_answer = None
        self.history = []