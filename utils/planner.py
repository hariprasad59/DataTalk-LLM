"""
DataTalk - Query Planner
Classifies user queries and builds execution plans
"""

import json
import re
from groq import Groq
import os


class Planner:
    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def build_plan(self, user_query: str, columns: list):
        q = user_query.lower().strip()
        
        # ============ RULE-BASED CLASSIFICATION (Fast, no API) ============
        
        # ----- META: Dataset information -----
        # Numeric columns (check BEFORE generic columns)
        if any(k in q for k in ["numeric column", "numerical column", "number column", 
                                 "which columns are numeric", "numeric cols", "numerical cols",
                                 "int column", "float column"]):
            return self._meta("numeric_columns")
        
        # Categorical columns
        if any(k in q for k in ["categorical column", "category column", "text column", 
                                 "string column", "object column", "categorical cols"]):
            return self._meta("categorical_columns")
        
        # All columns (generic)
        if any(k in q for k in ["column name", "all columns", "list columns", "what columns",
                                 "show columns", "fields", "headers"]) and "numeric" not in q and "categorical" not in q:
            return self._meta("columns")
        
        # Row count
        if any(k in q for k in ["how many rows", "row count", "number of rows", "total rows", "count of rows"]):
            return self._meta("rows")
        
        # Shape/dimensions
        if any(k in q for k in ["shape", "dimensions", "size of data"]):
            return self._meta("shape")
        
        # Data types
        if any(k in q for k in ["data type", "dtype", "column type", "types of columns"]):
            return self._meta("dtypes")
        
        # ----- DATA QUALITY -----
        # Missing values
        if any(k in q for k in ["missing value", "null value", "na value", "missing data", 
                                 "null data", "how many missing", "count missing", "find missing"]):
            return self._meta("missing_values")
        
        # Duplicates
        if any(k in q for k in ["duplicate", "duplicated", "repeated rows"]):
            return self._meta("duplicates")
        
        # Outliers
        if any(k in q for k in ["outlier", "anomal", "extreme value"]):
            return self._meta("outliers")
        
        # ----- STATISTICS -----
        # Summary/describe
        if any(k in q for k in ["summary", "describe", "overview", "statistics", "stats"]):
            return self._meta("summary")
        
        # Correlation - check for specific column correlation queries
        if any(k in q for k in ["correlate", "correlation", "relationship"]):
            # "What correlates with X?" or "correlations for X"
            match = re.search(r'(?:correlate|correlation)s?\s+(?:with|for|of)\s+(\w+)', q)
            if match:
                col_hint = match.group(1)
                for col in columns:
                    if col_hint in col.lower() or col.lower().replace("_", "") in col_hint:
                        return self._build_correlation_plan(q, columns, target_col=col)
            
            # "Relationship between X and Y"
            match = re.search(r'relationship\s+between\s+(\w+)\s+and\s+(\w+)', q)
            if match:
                col1_hint = match.group(1)
                col2_hint = match.group(2)
                col1, col2 = None, None
                for col in columns:
                    col_lower = col.lower().replace("_", "")
                    if col1_hint in col_lower or col_lower in col1_hint:
                        col1 = col
                    if col2_hint in col_lower or col_lower in col2_hint:
                        col2 = col
                if col1 and col2:
                    return self._build_correlation_plan(q, columns, col1=col1, col2=col2)
            
            # Generic correlation matrix
            return self._meta("correlation")
        
        # ----- VISUALIZATION (detect chart type) -----
        chart_keywords = {
            "heatmap": ["heatmap", "heat map", "correlation matrix", "correlation heatmap"],
            "histogram": ["histogram", "distribution of", "frequency of", "spread of"],
            "pie": ["pie chart", "pie graph", "proportion", "percentage breakdown"],
            "bar": ["bar chart", "bar graph", "bar plot", "compare by", "by category"],
            "line": ["line chart", "line graph", "trend", "over time", "time series", "monthly", "yearly", "daily"],
            "scatter": ["scatter", "scatter plot", "vs", "versus", "relationship", "plot .* against"],
            "box": ["box plot", "boxplot", "box chart", "quartile"],
        }
        
        for chart_type, keywords in chart_keywords.items():
            if any(k in q for k in keywords):
                return self._build_viz_plan(q, columns, chart_type)
        
        # Generic plot/chart/graph/show request
        if any(k in q for k in ["plot", "chart", "graph", "visuali", "show me"]):
            return self._build_viz_plan(q, columns, "auto")
        
        # ----- GROUP BY / COMPARE (check BEFORE aggregations) -----
        # Check for "which X has/is" patterns (e.g., "which city has the highest", "which bhk type is most common")
        if re.search(r'which\s+[\w\s]+\s+(has|have|had|is|are|was|were)\s', q):
            return self._build_groupby_plan(q, columns)
        
        # Check for "most common/popular/frequent" patterns
        if any(k in q for k in ["most common", "most popular", "most frequent", "least common", "least popular"]):
            return self._build_groupby_plan(q, columns)
        
        # Check for "X by Y" patterns (e.g., "average price by city")
        if re.search(r'(average|avg|mean|sum|total|max|min|count).*(by|per|for each|across)\s+\w+', q):
            return self._build_groupby_plan(q, columns)
        
        if any(k in q for k in ["group by", "grouped by", "by each", "per ", "for each", 
                                 "compare", "comparison", "across"]):
            return self._build_groupby_plan(q, columns)
        
        # Simple "X by Y" pattern (e.g., "books by genre", "sales by region")
        match = re.search(r'(\w+)\s+by\s+(\w+)', q)
        if match:
            return self._build_groupby_plan(q, columns)
        
        # ----- AGGREGATIONS (simple, no grouping) -----
        agg_keywords = {
            "sum": ["total ", "sum of", "add up", "sum up", "total of"],
            "mean": ["average", "avg", "mean of", "mean "],
            "max": ["maximum", "max of", "highest", "largest", "top 1 "],
            "min": ["minimum", "min of", "lowest", "smallest"],
            "count": ["count of", "how many", "number of unique"],
            "std": ["standard deviation", "std dev", "std of"],
            "median": ["median", "middle value"],
        }
        
        for agg_type, keywords in agg_keywords.items():
            if any(k in q for k in keywords):
                return self._build_agg_plan(q, columns, agg_type)
        
        # ----- TOP N / SORT -----
        if any(k in q for k in ["top ", "bottom ", "first ", "last ", "highest ", "lowest ", "best ", "worst "]):
            return self._build_topn_plan(q, columns)
        
        # ----- FILTER -----
        if any(k in q for k in ["where ", "filter", "only ", "greater than", "less than", "equal to", "between",
                                 "with ", "without ", "having "]):
            return self._build_filter_plan(q, columns)
        
        # ----- SAMPLE DATA -----
        if any(k in q for k in ["show data", "preview", "sample", "head", "first few", "show me the data"]):
            return self._meta("sample")
        
        # ============ LLM FALLBACK for complex queries ============
        return self._llm_plan(user_query, columns)

    # ==================== META OPERATIONS ====================
    def _meta(self, op):
        return {
            "task": "meta",
            "operation": op,
            "x": None,
            "y": None,
            "group_by": None,
            "agg": None,
            "chart": None,
            "n": None,
            "filter": None
        }

    # ==================== VISUALIZATION PLAN ====================
    def _build_viz_plan(self, query: str, columns: list, chart_type: str):
        # Extract column names from query
        cols_found = self._extract_columns(query, columns)
        
        x_col = cols_found[0] if len(cols_found) > 0 else None
        y_col = cols_found[1] if len(cols_found) > 1 else None
        
        return {
            "task": "visualize",
            "operation": "chart",
            "x": x_col,
            "y": y_col,
            "group_by": None,
            "agg": None,
            "chart": chart_type,
            "n": None,
            "filter": None
        }

    # ==================== CORRELATION PLAN ====================
    def _build_correlation_plan(self, query: str, columns: list, target_col: str = None, col1: str = None, col2: str = None):
        """Build plan for specific correlation queries"""
        if col1 and col2:
            # Relationship between two specific columns
            return {
                "task": "correlation_pair",
                "operation": "correlation",
                "x": col1,
                "y": col2,
                "group_by": None,
                "agg": None,
                "chart": "scatter",
                "n": None,
                "filter": None
            }
        elif target_col:
            # What correlates with this column
            return {
                "task": "correlation_with",
                "operation": "correlation",
                "x": target_col,
                "y": None,
                "group_by": None,
                "agg": None,
                "chart": "bar",
                "n": 10,
                "filter": None
            }
        else:
            # Full correlation matrix
            return self._meta("correlation")

    # ==================== AGGREGATION PLAN ====================
    def _build_agg_plan(self, query: str, columns: list, agg_type: str):
        cols_found = self._extract_columns(query, columns)
        group_col = self._extract_group_column(query, columns)
        
        # Extract filter condition (e.g., "for 3 BHK", "in Mumbai", "where city = Delhi")
        filter_condition = self._extract_filter_condition(query, columns)
        
        # Determine the value column (what to aggregate)
        # Should be numeric column like 'price', not the filter column
        x_col = None
        filter_col = filter_condition.get("column") if filter_condition else None
        
        for col in cols_found:
            col_lower = col.lower()
            # Skip the filter column
            if filter_col and col.lower() == filter_col.lower():
                continue
            # Prefer numeric-sounding columns
            if any(kw in col_lower for kw in ['price', 'cost', 'revenue', 'profit', 'sales', 'amount', 'value', 'total', 'size', 'area', 'sqft']):
                x_col = col
                break
        
        # Fallback: use first non-filter column
        if not x_col:
            for col in cols_found:
                if not filter_col or col.lower() != filter_col.lower():
                    x_col = col
                    break
        
        return {
            "task": "aggregate",
            "operation": agg_type,
            "x": x_col,
            "y": None,
            "group_by": group_col,
            "agg": agg_type,
            "chart": "bar" if group_col else None,
            "n": None,
            "filter": filter_condition
        }

    # ==================== TOP N PLAN ====================
    def _build_topn_plan(self, query: str, columns: list):
        # Extract N from query (e.g., "top 10", "first 5")
        n_match = re.search(r'(top|bottom|first|last|highest|lowest|best|worst)\s*(\d+)', query)
        n = int(n_match.group(2)) if n_match else 10
        ascending = any(k in query for k in ["bottom", "last", "lowest", "worst"])
        
        cols_found = self._extract_columns(query, columns)
        sort_col = cols_found[0] if cols_found else None
        
        return {
            "task": "topn",
            "operation": "bottom" if ascending else "top",
            "x": sort_col,
            "y": None,
            "group_by": None,
            "agg": None,
            "chart": "bar",
            "n": n,
            "filter": None
        }

    # ==================== GROUP BY PLAN ====================
    def _build_groupby_plan(self, query: str, columns: list):
        cols_found = self._extract_columns(query, columns)
        query_lower = query.lower()
        
        # Check for "most common/popular/frequent" - these need count aggregation + find max
        is_most_common = any(k in query_lower for k in ["most common", "most popular", "most frequent"])
        is_least_common = any(k in query_lower for k in ["least common", "least popular", "least frequent"])
        
        # Detect aggregation type
        agg = "sum"
        if is_most_common or is_least_common:
            agg = "count"  # Count occurrences to find most/least common
        elif any(k in query_lower for k in ["average", "avg", "mean"]): agg = "mean"
        elif any(k in query_lower for k in ["count", "how many"]): agg = "count"
        elif any(k in query_lower for k in ["max", "highest", "best", "top"]): agg = "max"
        elif any(k in query_lower for k in ["min", "lowest", "worst", "bottom"]): agg = "min"
        
        # Smart column assignment: separate categorical (group by) from numeric (value)
        group_col = None
        value_col = None
        
        # First, try to extract explicit group column from "by city", "which city has", etc.
        group_col = self._extract_group_column(query, columns)
        
        # If query mentions "price", "revenue", etc., search ALL columns for a match
        value_keywords = ['price', 'cost', 'revenue', 'profit', 'sales', 'amount', 'size', 'area',
                         'sqft', 'age', 'count', 'total', 'rate', 'score', 'value']
        
        # Check if query mentions any value keyword
        for keyword in value_keywords:
            if keyword in query_lower:
                # Find a column containing this keyword
                for col in columns:
                    if keyword in col.lower() and col != group_col:
                        value_col = col
                        break
                if value_col:
                    break
        
        # Categorize found columns if value not found yet
        if not value_col:
            for col in cols_found:
                col_lower = col.lower()
                # Common categorical indicators
                is_likely_categorical = any(cat in col_lower for cat in 
                    ['city', 'state', 'region', 'country', 'type', 'category', 'status', 
                     'name', 'locality', 'facing', 'owner', 'bhk', 'amenities', 'security'])
                # Common numeric indicators  
                is_likely_numeric = any(num in col_lower for num in value_keywords)
                
                if is_likely_categorical and not group_col:
                    group_col = col
                elif is_likely_numeric and not value_col:
                    value_col = col
        
        # Fallback: if we still don't have assignments
        if not group_col and cols_found:
            group_col = cols_found[0]
        
        # value_col will be auto-detected in executor if not set here
        
        # For "most common" queries, we want the top 1 result
        n = None
        if is_most_common:
            n = 1  # Get the most common (top 1 by count)
        elif is_least_common:
            n = -1  # Get the least common (bottom 1 by count)
        
        return {
            "task": "groupby",
            "operation": agg,
            "x": value_col,
            "y": None,
            "group_by": group_col,
            "agg": agg,
            "chart": "bar",
            "n": n,
            "filter": None
        }

    # ==================== FILTER PLAN ====================
    def _build_filter_plan(self, query: str, columns: list):
        cols_found = self._extract_columns(query, columns)
        filter_condition = self._extract_filter_condition(query, columns)
        
        return {
            "task": "filter",
            "operation": "filter",
            "x": cols_found[0] if cols_found else None,
            "y": None,
            "group_by": None,
            "agg": None,
            "chart": None,
            "n": 20,
            "filter": filter_condition if filter_condition else {"query": query}  # Structured filter or raw query
        }

    # ==================== HELPER: Extract columns ====================
    def _extract_columns(self, query: str, columns: list) -> list:
        """Extract column names mentioned in the query"""
        found = []
        query_lower = query.lower()
        query_words = set(re.findall(r'\w+', query_lower))
        
        # Sort columns by length (longest first) to match longer names first
        sorted_cols = sorted(columns, key=len, reverse=True)
        
        for col in sorted_cols:
            col_lower = col.lower()
            # Check exact match or with underscores replaced by spaces
            col_variants = [col_lower, col_lower.replace("_", " "), col_lower.replace("_", "")]
            
            for variant in col_variants:
                if variant in query_lower and col not in found:
                    found.append(col)
                    break
            else:
                # Check if any significant word from column name is in query
                col_words = set(re.findall(r'\w+', col_lower))
                # Remove common words
                col_words -= {'in', 'of', 'the', 'a', 'an', 'per', 'by', 'is', 'are'}
                
                # Check for partial match (at least one meaningful word)
                matching_words = col_words & query_words
                if matching_words and col not in found:
                    # Prioritize columns with more matching words
                    found.append(col)
        
        return found

    def _extract_group_column(self, query: str, columns: list) -> str:
        """Extract the column to group by"""
        query_lower = query.lower()
        
        # Look for "which <column> has/is", "by <column>", "per <column>", etc.
        # Include multi-word patterns (e.g., "which bhk type is")
        patterns = [
            r'which\s+([\w\s]+?)\s+(?:has|have|had|is|are|was|were)\s',  # "which city has", "which bhk type is"
            r'by\s+(\w+)',           # "by city"
            r'per\s+(\w+)',          # "per region"
            r'for each\s+(\w+)',     # "for each state"
            r'grouped by\s+(\w+)',   # "grouped by city"
            r'across\s+(\w+)',       # "across regions"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query_lower)
            if match:
                phrase = match.group(1).strip()
                words = phrase.split()
                
                # Try to match each word or the whole phrase against column names
                for col in columns:
                    col_lower = col.lower()
                    col_normalized = col_lower.replace("_", "").replace(" ", "")
                    
                    # Check if any word from the phrase matches
                    for word in words:
                        word_normalized = word.lower()
                        if word_normalized in col_lower or col_normalized == word_normalized:
                            return col
                    
                    # Also check if phrase matches (without spaces/underscores)
                    phrase_normalized = phrase.replace(" ", "")
                    if phrase_normalized in col_normalized or col_normalized in phrase_normalized:
                        return col
        return None

    def _extract_filter_condition(self, query: str, columns: list) -> dict:
        """Extract filter conditions like 'for 3 BHK', 'in Mumbai', 'with parking space'"""
        query_lower = query.lower()
        
        # Pattern 0: "with/without <feature>" e.g., "with parking space", "without security"
        # Handle boolean/Yes-No columns
        has_with = "with " in query_lower
        has_without = "without " in query_lower
        
        if has_with or has_without:
            # Extract the feature mentioned after with/without
            match = re.search(r'with(?:out)?\s+([\w\s]+?)(?:\s+(?:and|or|$|,|\?))', query_lower)
            if match:
                feature = match.group(1).strip()
            else:
                # Simpler extraction
                if has_without:
                    feature = query_lower.split("without ")[-1].split()[0:2]
                    feature = " ".join(feature).strip()
                else:
                    feature = query_lower.split("with ")[-1].split()[0:2]
                    feature = " ".join(feature).strip()
            
            # Find matching column
            feature_normalized = feature.replace(" ", "").replace("_", "")
            for col in columns:
                col_lower = col.lower()
                col_normalized = col_lower.replace(" ", "").replace("_", "")
                
                # Check if feature matches column name
                if (feature_normalized in col_normalized or 
                    col_normalized in feature_normalized or
                    any(word in col_lower for word in feature.split())):
                    # Determine value based on with/without
                    value = "No" if has_without else "Yes"
                    return {"column": col, "operator": "==", "value": value}
        
        # Pattern 1: "for <value> <column>" e.g., "for 3 BHK", "for 2 bedroom"
        match = re.search(r'for\s+(\d+)\s+(\w+)', query_lower)
        if match:
            value = int(match.group(1))
            col_hint = match.group(2)
            # Find matching column
            for col in columns:
                col_lower = col.lower().replace("_", "")
                if col_hint in col_lower or col_lower in col_hint:
                    return {"column": col, "operator": "==", "value": value}
        
        # Pattern 2: "in <city/state>" e.g., "in Mumbai", "in Delhi"
        match = re.search(r'\bin\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)', query)
        if match:
            value = match.group(1)
            # Find city/state/location column
            for col in columns:
                col_lower = col.lower()
                if any(loc in col_lower for loc in ['city', 'state', 'region', 'location', 'place', 'area']):
                    return {"column": col, "operator": "==", "value": value}
        
        # Pattern 3: "where <column> = <value>" or "<column> = <value>"
        match = re.search(r'where\s+(\w+)\s*(=|==|>|<|>=|<=)\s*(\d+)', query_lower)
        if match:
            col_hint = match.group(1)
            operator = match.group(2)
            value = int(match.group(3))
            for col in columns:
                if col_hint in col.lower():
                    return {"column": col, "operator": operator, "value": value}
        
        # Pattern 4: "<column> <value>" with known column names e.g., "3bhk", "3 bhk"
        for col in columns:
            col_lower = col.lower().replace("_", "")
            # Check for patterns like "3bhk", "3 bhk", "bhk 3"
            patterns = [
                rf'(\d+)\s*{re.escape(col_lower)}',  # "3bhk" or "3 bhk"
                rf'{re.escape(col_lower)}\s*(\d+)',   # "bhk3" or "bhk 3"
            ]
            for pattern in patterns:
                match = re.search(pattern, query_lower.replace("_", ""))
                if match:
                    value = int(match.group(1))
                    return {"column": col, "operator": "==", "value": value}
        
        return None

    # ==================== LLM FALLBACK ====================
    def _llm_plan(self, query: str, columns: list):
        """Use LLM to understand complex queries"""
        prompt = f"""You are a data analysis query planner.

Dataset columns: {columns}

User question: "{query}"

Analyze the question and return a JSON plan with these fields:
{{
    "task": "meta|aggregate|groupby|visualize|topn|filter|general",
    "operation": "specific operation like sum/mean/max/min/count/correlation/etc or null",
    "x": "primary column name from the list or null",
    "y": "secondary column name from the list or null",
    "group_by": "column to group by or null",
    "agg": "aggregation type (sum/mean/max/min/count/std/median) or null",
    "chart": "chart type (bar/line/scatter/pie/histogram/box/heatmap) or null",
    "n": "number for top-N queries or null",
    "filter": "filter condition or null"
}}

Rules:
- Only use column names from the provided list
- task="general" only if the question is NOT about the data
- For "which X performed best" questions, use task="groupby" with agg="max" or "sum"
- For visualization requests, always set chart type
- Return ONLY valid JSON, no explanation

JSON:"""

        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            raw = response.choices[0].message.content.strip()
            # Extract JSON from response
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(raw[start:end])
        except Exception as e:
            print(f"LLM planning error: {e}")
        
        # Default fallback
        return {
            "task": "general",
            "operation": None,
            "x": None,
            "y": None,
            "group_by": None,
            "agg": None,
            "chart": None,
            "n": None,
            "filter": None
        }
