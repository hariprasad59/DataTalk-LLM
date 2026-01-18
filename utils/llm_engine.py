"""
DataTalk - LLM Engine
Main query processor that orchestrates planning and execution
"""

import pandas as pd
import numpy as np
from .planner import Planner
from .executor import Executor
from groq import Groq
import os


class LLMEngine:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.planner = Planner()
        self.executor = Executor(df)
        self.llm = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self._conversation_history = []
        self._last_plan = None  # Store last plan for "show code" requests

    def process(self, query: str) -> dict:
        """
        Process a user query and return results
        
        Returns:
            dict with keys: answer, result, visualization, code
        """
        query_lower = query.lower()
        
        # Check if user is asking for code/how it was done
        if self._is_asking_for_code(query_lower):
            return self._show_code_for_last_operation(query)
        
        # Build execution plan
        plan = self.planner.build_plan(query, list(self.df.columns))
        task = plan.get("task")
        
        # Handle general questions (not about data)
        if task == "general":
            return self._handle_general(query)
        
        # Store the plan for later "show code" requests
        self._last_plan = plan
        
        # Execute the plan
        exec_result = self.executor.run(plan)
        
        # Check if user wants code shown with the result
        show_code = self._should_show_code(query_lower)
        
        # Format response
        return {
            "answer": exec_result.get("answer", "Here is the result."),
            "result": exec_result.get("result"),
            "visualization": exec_result.get("figure"),
            "code": self._generate_code(plan) if show_code else None
        }

    def _is_asking_for_code(self, query: str) -> bool:
        """Check if user is asking how something was calculated"""
        code_request_patterns = [
            "how did you",
            "how do you",
            "how was",
            "show me the code",
            "show code",
            "give me the code",
            "python code",
            "what code",
            "show the code"
        ]
        return any(p in query for p in code_request_patterns)

    def _show_code_for_last_operation(self, query: str) -> dict:
        """Show code for the last executed operation"""
        if self._last_plan is None:
            return {
                "answer": "I haven't performed any calculations yet. Ask me something about your data first!",
                "result": None,
                "visualization": None,
                "code": None
            }
        
        code = self._generate_code(self._last_plan)
        task = self._last_plan.get("task")
        op = self._last_plan.get("operation") or self._last_plan.get("agg")
        col = self._last_plan.get("x")
        
        return {
            "answer": f"Here's the Python code I used to calculate the **{op}** of **{col}**:",
            "result": None,
            "visualization": None,
            "code": code
        }

    def _handle_general(self, query: str) -> dict:
        """Handle general questions using LLM"""
        try:
            # Provide context about the dataset
            context = f"""You are DataTalk AI, a helpful data analysis assistant.

The user has a dataset with:
- {len(self.df):,} rows and {len(self.df.columns)} columns
- Columns: {', '.join(self.df.columns[:15])}{'...' if len(self.df.columns) > 15 else ''}
- Numeric columns: {', '.join(self.df.select_dtypes(include=[np.number]).columns[:10])}

If the question is about data analysis, suggest specific queries they can ask.
Keep responses concise and helpful."""

            response = self.llm.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": context},
                    {"role": "user", "content": query}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            return {
                "answer": response.choices[0].message.content,
                "result": None,
                "visualization": None,
                "code": None
            }
        except Exception as e:
            return {
                "answer": f"I encountered an error: {str(e)}. Please try asking about your data specifically.",
                "result": None,
                "visualization": None,
                "code": None
            }

    def _should_show_code(self, query: str) -> bool:
        """Check if user wants to see the code with their query"""
        code_keywords = ["with code", "show code", "python", "script", "and code"]
        return any(k in query for k in code_keywords)

    def _generate_code(self, plan: dict) -> str:
        """Generate Python code for the operation"""
        task = plan.get("task")
        op = plan.get("operation") or plan.get("agg")
        x = plan.get("x")
        y = plan.get("y")
        group_by = plan.get("group_by")
        agg = plan.get("agg") or op
        chart = plan.get("chart")
        n = plan.get("n") or 10
        
        code_lines = ["import pandas as pd", "import numpy as np", ""]
        code_lines.append("# Assuming 'df' is your DataFrame")
        code_lines.append("")
        
        if task == "meta":
            if op == "summary":
                code_lines.append("# Summary statistics")
                code_lines.append("summary = df.describe()")
                code_lines.append("print(summary)")
            elif op == "missing_values":
                code_lines.append("# Missing values analysis")
                code_lines.append("missing = df.isnull().sum()")
                code_lines.append("missing_pct = (missing / len(df) * 100).round(2)")
                code_lines.append("missing_df = pd.DataFrame({'Missing': missing, 'Percent': missing_pct})")
                code_lines.append("print(missing_df[missing_df['Missing'] > 0])")
            elif op == "correlation":
                code_lines.append("# Correlation matrix")
                code_lines.append("import plotly.express as px")
                code_lines.append("corr = df.select_dtypes(include=[np.number]).corr()")
                code_lines.append("fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r')")
                code_lines.append("fig.show()")
            elif op == "numeric_columns":
                code_lines.append("# Get numeric columns")
                code_lines.append("numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()")
                code_lines.append("print(numeric_cols)")
            elif op == "categorical_columns":
                code_lines.append("# Get categorical columns")
                code_lines.append("cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()")
                code_lines.append("print(cat_cols)")
            elif op == "columns":
                code_lines.append("# Get all columns")
                code_lines.append("print(df.columns.tolist())")
            elif op == "outliers":
                code_lines.append("# Detect outliers using IQR method")
                code_lines.append("def detect_outliers(df, column):")
                code_lines.append("    Q1 = df[column].quantile(0.25)")
                code_lines.append("    Q3 = df[column].quantile(0.75)")
                code_lines.append("    IQR = Q3 - Q1")
                code_lines.append("    lower = Q1 - 1.5 * IQR")
                code_lines.append("    upper = Q3 + 1.5 * IQR")
                code_lines.append("    return ((df[column] < lower) | (df[column] > upper)).sum()")
        
        elif task == "aggregate":
            col_name = x or "column_name"
            if group_by:
                code_lines.append(f"# {agg.title() if agg else 'Aggregate'} of {col_name} grouped by {group_by}")
                code_lines.append(f"result = df.groupby('{group_by}')['{col_name}'].{agg}()")
                code_lines.append("print(result)")
            else:
                code_lines.append(f"# Calculate {agg} of {col_name}")
                code_lines.append(f"result = df['{col_name}'].{agg}()")
                code_lines.append(f"print(f'The {agg} of {col_name} is: {{result:,.2f}}')")
        
        elif task == "groupby":
            col_name = x or "value_column"
            grp_name = group_by or "group_column"
            agg_func = agg or "sum"
            code_lines.append(f"# Group by {grp_name} and calculate {agg_func}")
            code_lines.append(f"grouped = df.groupby('{grp_name}')['{col_name}'].{agg_func}().reset_index()")
            code_lines.append(f"grouped = grouped.sort_values('{col_name}', ascending=False)")
            code_lines.append("print(grouped)")
            if chart:
                code_lines.append("")
                code_lines.append("# Visualization")
                code_lines.append("import plotly.express as px")
                code_lines.append(f"fig = px.{chart}(grouped, x='{grp_name}', y='{col_name}')")
                code_lines.append("fig.show()")
        
        elif task == "visualize":
            code_lines.append("import plotly.express as px")
            code_lines.append("")
            if chart == "histogram":
                code_lines.append(f"# Histogram of {x}")
                code_lines.append(f"fig = px.histogram(df, x='{x}', title='Distribution of {x}')")
            elif chart == "scatter":
                code_lines.append(f"# Scatter plot: {x} vs {y}")
                code_lines.append(f"fig = px.scatter(df, x='{x}', y='{y}', title='{y} vs {x}')")
            elif chart == "bar":
                code_lines.append(f"# Bar chart")
                if y:
                    code_lines.append(f"fig = px.bar(df, x='{x}', y='{y}', title='{y} by {x}')")
                else:
                    code_lines.append(f"counts = df['{x}'].value_counts()")
                    code_lines.append(f"fig = px.bar(x=counts.index, y=counts.values, title='Count of {x}')")
            elif chart == "line":
                code_lines.append(f"# Line chart")
                code_lines.append(f"fig = px.line(df, x='{x}', y='{y}', title='{y} over {x}')")
            elif chart == "pie":
                code_lines.append(f"# Pie chart")
                code_lines.append(f"counts = df['{x}'].value_counts().head(10)")
                code_lines.append(f"fig = px.pie(values=counts.values, names=counts.index, title='Distribution of {x}')")
            elif chart == "box":
                code_lines.append(f"# Box plot")
                code_lines.append(f"fig = px.box(df, y='{x or y}', title='Box Plot of {x or y}')")
            elif chart == "heatmap":
                code_lines.append("# Correlation heatmap")
                code_lines.append("corr = df.select_dtypes(include=[np.number]).corr()")
                code_lines.append("fig = px.imshow(corr, text_auto=True)")
            code_lines.append("fig.show()")
        
        elif task == "topn":
            col_name = x or "column_name"
            code_lines.append(f"# Top {n} rows by {col_name}")
            code_lines.append(f"top_n = df.nlargest({n}, '{col_name}')")
            code_lines.append("print(top_n)")
        
        return "\n".join(code_lines)

    def get_quick_insights(self) -> dict:
        """Generate quick insights about the dataset"""
        insights = []
        
        # Basic info
        insights.append(f"📊 **Dataset Shape:** {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
        
        # Missing values
        missing = self.df.isnull().sum().sum()
        if missing > 0:
            insights.append(f"⚠️ **Missing Values:** {missing:,} total")
        else:
            insights.append("✅ **No missing values**")
        
        # Duplicates
        dups = self.df.duplicated().sum()
        if dups > 0:
            insights.append(f"⚠️ **Duplicates:** {dups:,} rows")
        
        # Numeric columns summary
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            insights.append(f"🔢 **Numeric Columns:** {len(numeric_cols)}")
        
        # Categorical columns summary
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            insights.append(f"📝 **Categorical Columns:** {len(cat_cols)}")
        
        return {
            "answer": "\n".join(insights),
            "result": None,
            "visualization": None,
            "code": None
        }
