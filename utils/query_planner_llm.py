from .llm_client import GroqLLM

class LLMQueryPlanner:
    def __init__(self, df):
        self.df = df
        self.llm = GroqLLM()

    def build_plan(self, user_query: str):
        columns = list(self.df.columns)
        dtypes = {c: str(self.df[c].dtype) for c in columns}

        prompt = f"""
You are a data analysis planner.

Dataset columns and types:
{dtypes}

User question:
"{user_query}"

Return ONLY valid JSON with this schema:

{{
  "task": "aggregate | compare | visualize | code | general",
  "operation": "sum | mean | max | min | count | correlation | trend | distribution | none",
  "x": "column or null",
  "y": "column or null",
  "group_by": "column or null",
  "chart": "bar | line | pie | scatter | histogram | heatmap | none",
  "explain": false,
  "code": false
}}

Rules:
- If question is general (not about data), task = "general"
- If user asks for python code, code = true
- If user asks for plot, chart must be set
- Never invent columns
- Never return text, only JSON
"""

        plan = self.llm.ask_json(prompt, smart=True)
        return plan
