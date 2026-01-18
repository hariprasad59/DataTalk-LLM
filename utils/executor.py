"""
DataTalk - Query Executor
Executes plans and generates results + visualizations
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


class Executor:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._numeric_cols = None
        self._categorical_cols = None
    
    @property
    def numeric_cols(self):
        if self._numeric_cols is None:
            self._numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        return self._numeric_cols
    
    @property
    def categorical_cols(self):
        if self._categorical_cols is None:
            self._categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        return self._categorical_cols

    def run(self, plan: dict) -> dict:
        """Execute a plan and return results"""
        task = plan.get("task")
        
        try:
            if task == "meta":
                return self._execute_meta(plan)
            elif task == "aggregate":
                return self._execute_aggregate(plan)
            elif task == "groupby":
                return self._execute_groupby(plan)
            elif task == "visualize":
                return self._execute_visualize(plan)
            elif task == "topn":
                return self._execute_topn(plan)
            elif task == "filter":
                return self._execute_filter(plan)
            elif task == "compare":
                return self._execute_groupby(plan)  # Same as groupby
            elif task == "correlation_with":
                return self._execute_correlation_with(plan)
            elif task == "correlation_pair":
                return self._execute_correlation_pair(plan)
            else:
                return {"result": None, "figure": None, "answer": "I couldn't process that request."}
        except Exception as e:
            return {"result": None, "figure": None, "answer": f"Error: {str(e)}"}

    # ==================== META OPERATIONS ====================
    def _execute_meta(self, plan: dict) -> dict:
        op = plan.get("operation")
        
        if op == "columns":
            cols_df = pd.DataFrame({
                "Column": self.df.columns,
                "Type": [str(self.df[c].dtype) for c in self.df.columns],
                "Non-Null": [self.df[c].count() for c in self.df.columns]
            })
            return {
                "result": cols_df,
                "figure": None,
                "answer": f"Your dataset has **{len(self.df.columns)} columns**:"
            }
        
        elif op == "numeric_columns":
            cols_df = pd.DataFrame({"Numeric Columns": self.numeric_cols})
            return {
                "result": cols_df,
                "figure": None,
                "answer": f"Your dataset has **{len(self.numeric_cols)} numeric columns**:"
            }
        
        elif op == "categorical_columns":
            cols_df = pd.DataFrame({"Categorical Columns": self.categorical_cols})
            return {
                "result": cols_df,
                "figure": None,
                "answer": f"Your dataset has **{len(self.categorical_cols)} categorical columns**:"
            }
        
        elif op == "rows":
            return {
                "result": None,
                "figure": None,
                "answer": f"The dataset has **{len(self.df):,} rows**."
            }
        
        elif op == "shape":
            return {
                "result": None,
                "figure": None,
                "answer": f"Dataset shape: **{self.df.shape[0]:,} rows × {self.df.shape[1]} columns**"
            }
        
        elif op == "dtypes":
            dtypes_df = pd.DataFrame({
                "Column": self.df.columns,
                "Data Type": [str(self.df[c].dtype) for c in self.df.columns]
            })
            return {
                "result": dtypes_df,
                "figure": None,
                "answer": "**Data types for each column:**"
            }
        
        elif op == "missing_values":
            missing = self.df.isnull().sum()
            missing_df = pd.DataFrame({
                "Column": missing.index,
                "Missing Count": missing.values,
                "Missing %": (missing.values / len(self.df) * 100).round(2)
            })
            missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
            
            if len(missing_df) == 0:
                return {
                    "result": None,
                    "figure": None,
                    "answer": "✅ **No missing values** in the dataset!"
                }
            
            # Create visualization
            fig = px.bar(missing_df, x="Column", y="Missing Count", 
                        color="Missing %", color_continuous_scale="Reds",
                        title="Missing Values by Column")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            
            return {
                "result": missing_df,
                "figure": fig,
                "answer": f"Found **{missing_df['Missing Count'].sum():,} missing values** across {len(missing_df)} columns:"
            }
        
        elif op == "duplicates":
            dup_count = self.df.duplicated().sum()
            return {
                "result": None,
                "figure": None,
                "answer": f"Found **{dup_count:,} duplicate rows** ({dup_count/len(self.df)*100:.2f}% of data)." if dup_count > 0 else "✅ **No duplicate rows** in the dataset!"
            }
        
        elif op == "outliers":
            outlier_info = []
            for col in self.numeric_cols:
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                outliers = ((self.df[col] < lower) | (self.df[col] > upper)).sum()
                if outliers > 0:
                    outlier_info.append({
                        "Column": col,
                        "Outliers": outliers,
                        "Outlier %": round(outliers / len(self.df) * 100, 2)
                    })
            
            if not outlier_info:
                return {
                    "result": None,
                    "figure": None,
                    "answer": "✅ **No significant outliers** detected (using IQR method)."
                }
            
            outlier_df = pd.DataFrame(outlier_info).sort_values("Outliers", ascending=False)
            return {
                "result": outlier_df,
                "figure": None,
                "answer": f"Found outliers in **{len(outlier_df)} columns** (IQR method):"
            }
        
        elif op == "summary":
            summary = self.df.describe(include='all').T
            summary = summary.round(2)
            return {
                "result": summary,
                "figure": None,
                "answer": "**Dataset Summary Statistics:**"
            }
        
        elif op == "correlation":
            if len(self.numeric_cols) < 2:
                return {
                    "result": None,
                    "figure": None,
                    "answer": "Need at least 2 numeric columns for correlation analysis."
                }
            
            corr = self.df[self.numeric_cols].corr().round(3)
            
            # Create heatmap
            fig = go.Figure(data=go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.index,
                colorscale="RdBu_r",
                zmid=0,
                text=corr.values.round(2),
                texttemplate="%{text}",
                textfont={"size": 10}
            ))
            fig.update_layout(
                title="Correlation Heatmap",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=500
            )
            
            return {
                "result": corr,
                "figure": fig,
                "answer": "**Correlation Matrix** for numeric columns:"
            }
        
        elif op == "sample":
            return {
                "result": self.df.head(10),
                "figure": None,
                "answer": "**First 10 rows** of the dataset:"
            }
        
        return {"result": None, "figure": None, "answer": "Operation not recognized."}

    # ==================== AGGREGATION ====================
    def _execute_aggregate(self, plan: dict) -> dict:
        op = plan.get("operation") or plan.get("agg")
        col = plan.get("x")
        group_by = plan.get("group_by")
        filter_cond = plan.get("filter")
        
        # Apply filter if present
        df_to_use = self.df
        filter_desc = ""
        
        if filter_cond:
            filter_col = filter_cond.get("column")
            filter_op = filter_cond.get("operator", "==")
            filter_val = filter_cond.get("value")
            
            if filter_col and filter_col in self.df.columns:
                if filter_op == "==" or filter_op == "=":
                    df_to_use = self.df[self.df[filter_col] == filter_val]
                elif filter_op == ">":
                    df_to_use = self.df[self.df[filter_col] > filter_val]
                elif filter_op == "<":
                    df_to_use = self.df[self.df[filter_col] < filter_val]
                elif filter_op == ">=":
                    df_to_use = self.df[self.df[filter_col] >= filter_val]
                elif filter_op == "<=":
                    df_to_use = self.df[self.df[filter_col] <= filter_val]
                
                filter_desc = f" for **{filter_col} = {filter_val}**"
                
                if len(df_to_use) == 0:
                    return {
                        "result": None,
                        "figure": None,
                        "answer": f"No data found where {filter_col} = {filter_val}"
                    }
        
        # If no column specified, try to find a price/value column first
        if not col:
            for c in self.numeric_cols:
                if any(kw in c.lower() for kw in ['price', 'cost', 'revenue', 'profit', 'sales', 'amount', 'value']):
                    col = c
                    break
            if not col and self.numeric_cols:
                col = self.numeric_cols[0]
        
        if not col or col not in self.df.columns:
            return {
                "result": None,
                "figure": None,
                "answer": f"Could not find a valid column to aggregate."
            }
        
        # Check if column is numeric
        if col not in self.numeric_cols:
            return {
                "result": None,
                "figure": None,
                "answer": f"Column '{col}' is not numeric. Aggregation requires numeric columns."
            }
        
        # Simple aggregation (no grouping)
        if not group_by:
            agg_funcs = {
                "sum": df_to_use[col].sum(),
                "mean": df_to_use[col].mean(),
                "max": df_to_use[col].max(),
                "min": df_to_use[col].min(),
                "count": df_to_use[col].count(),
                "std": df_to_use[col].std(),
                "median": df_to_use[col].median()
            }
            
            result = agg_funcs.get(op, df_to_use[col].mean())
            
            # Format result
            if isinstance(result, float):
                result_str = f"{result:,.2f}"
            else:
                result_str = f"{result:,}"
            
            return {
                "result": result,
                "figure": None,
                "answer": f"The **{op}** of **{col}**{filter_desc} is **{result_str}**"
            }
        
        # Grouped aggregation
        return self._execute_groupby(plan)

    # ==================== GROUP BY ====================
    def _execute_groupby(self, plan: dict) -> dict:
        group_col = plan.get("group_by")
        value_col = plan.get("x")
        agg = plan.get("agg") or plan.get("operation") or "sum"
        chart_type = plan.get("chart") or "bar"
        n = plan.get("n")  # For "most common" (n=1) or "least common" (n=-1)
        
        # Auto-detect group column if not specified
        if not group_col and self.categorical_cols:
            group_col = self.categorical_cols[0]
        
        if not group_col or group_col not in self.df.columns:
            return {
                "result": None,
                "figure": None,
                "answer": "Could not identify a column to group by."
            }
        
        # Check if the column has complex multi-value text (e.g., "#1 in Genre1,#2 in Genre2")
        # Detect by checking if values contain commas and ranking patterns
        sample_values = self.df[group_col].dropna().head(100).astype(str)
        has_multi_values = sample_values.str.contains(',').mean() > 0.3
        has_ranking = sample_values.str.contains(r'#\d+\s*(in|IN)', regex=True).mean() > 0.1
        
        if has_multi_values and has_ranking:
            # Parse complex text column
            return self._execute_text_category_analysis(group_col)
        
        # For count aggregation (like "most common"), we don't need value_col
        # We count the occurrences of each category
        if agg == "count":
            # Count occurrences
            grouped = self.df.groupby(group_col).size().reset_index(name='Count')
            value_col = 'Count'
        else:
            # Smart value column detection - prioritize price/revenue columns
            if not value_col or value_col not in self.numeric_cols:
                # Look for common value columns
                priority_keywords = ['price', 'revenue', 'sales', 'profit', 'cost', 'amount', 'value', 'total']
                for keyword in priority_keywords:
                    for col in self.numeric_cols:
                        if keyword in col.lower():
                            value_col = col
                            break
                    if value_col and value_col in self.numeric_cols:
                        break
                
                # Fallback to first numeric column
                if not value_col and self.numeric_cols:
                    value_col = self.numeric_cols[0]
            
            if not group_col or group_col not in self.df.columns:
                return {
                    "result": None,
                    "figure": None,
                    "answer": "Could not identify a column to group by."
                }
            
            if not value_col or value_col not in self.df.columns:
                # Just count by group
                grouped = self.df.groupby(group_col).size().reset_index(name='Count')
                value_col = 'Count'
                agg = 'count'
            else:
                # Ensure value_col is numeric
                if value_col not in self.numeric_cols:
                    # Try to find a price column
                    for col in self.numeric_cols:
                        if 'price' in col.lower():
                            value_col = col
                            break
                    else:
                        value_col = self.numeric_cols[0] if self.numeric_cols else None
                
                if not value_col:
                    grouped = self.df.groupby(group_col).size().reset_index(name='Count')
                    value_col = 'Count'
                    agg = 'count'
                else:
                    # Group and aggregate
                    grouped = self.df.groupby(group_col)[value_col].agg(agg).reset_index()
        
        # Sort appropriately: ascending for "least common" (n=-1), descending otherwise
        ascending = n is not None and n < 0
        grouped = grouped.sort_values(value_col, ascending=ascending)
        grouped.columns = [group_col, value_col]
        
        # Apply n limit for "most common" / "least common" queries
        if n is not None:
            limit = abs(n)
            grouped = grouped.head(limit)
            
            # For single result (most/least common), return specific answer
            if limit == 1 and len(grouped) > 0:
                best = grouped.iloc[0]
                if value_col == 'Count':
                    answer = f"The **most common {group_col}** is **{best[group_col]}** with **{int(best[value_col]):,}** occurrences."
                else:
                    answer = f"The **{'lowest' if ascending else 'highest'} {agg} {value_col}** is **{best[group_col]}** with **{best[value_col]:,.2f}**"
                
                return {
                    "result": best[group_col],
                    "figure": None,
                    "answer": answer
                }
        else:
            grouped = grouped.head(20)
        
        # Create chart
        if chart_type == "pie":
            fig = px.pie(grouped, names=group_col, values=value_col,
                        title=f"{agg.title()} of {value_col} by {group_col}")
        else:
            fig = px.bar(grouped, x=group_col, y=value_col,
                        title=f"{agg.title()} of {value_col} by {group_col}",
                        color=value_col, color_continuous_scale="Viridis")
        
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        
        # Find best/worst
        best = grouped.iloc[0]
        
        return {
            "result": grouped,
            "figure": fig,
            "answer": f"**{agg.title()} of {value_col} by {group_col}:**\n\n🏆 **Top:** {best[group_col]} ({best[value_col]:,.2f})"
        }

    # ==================== TEXT CATEGORY ANALYSIS ====================
    def _execute_text_category_analysis(self, column: str) -> dict:
        """Parse complex text columns like genre rankings and count categories"""
        import re
        from collections import Counter
        
        all_categories = []
        
        for value in self.df[column].dropna():
            # Split by comma
            parts = str(value).split(',')
            
            for part in parts:
                part = part.strip()
                # Remove ranking patterns like "#1 in ", "#2 in "
                cleaned = re.sub(r'^#?\d+\s*(in|IN|In)\s*', '', part)
                # Remove parenthetical notes like "(See Top 100...)"
                cleaned = re.sub(r'\([^)]*\)', '', cleaned)
                # Remove leading/trailing whitespace and special chars
                cleaned = cleaned.strip().strip('#').strip()
                
                if cleaned and len(cleaned) > 2:
                    all_categories.append(cleaned)
        
        # Count categories
        category_counts = Counter(all_categories)
        top_20 = category_counts.most_common(20)
        
        if not top_20:
            return {
                "result": None,
                "figure": None,
                "answer": f"Could not extract categories from '{column}'."
            }
        
        result_df = pd.DataFrame(top_20, columns=['Category', 'Count'])
        
        # Create bar chart
        fig = px.bar(
            result_df,
            x='Category',
            y='Count',
            title=f'Top Categories in {column} (extracted)',
            color='Count',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-45
        )
        
        top_category = top_20[0]
        total_categories = len(category_counts)
        
        return {
            "result": result_df,
            "figure": fig,
            "answer": f"**Extracted {total_categories} unique categories from '{column}':**\n\n🏆 **Most common:** {top_category[0]} ({top_category[1]:,} books)"
        }

    # ==================== TOP N ====================
    def _execute_topn(self, plan: dict) -> dict:
        col = plan.get("x")
        n = plan.get("n") or 10
        ascending = plan.get("operation") == "bottom"
        
        if not col and self.numeric_cols:
            col = self.numeric_cols[0]
        
        if not col or col not in self.df.columns:
            return {
                "result": None,
                "figure": None,
                "answer": "Could not identify a column for top-N analysis."
            }
        
        sorted_df = self.df.sort_values(col, ascending=ascending).head(n)
        
        # Create bar chart
        fig = px.bar(sorted_df, y=col, title=f"{'Bottom' if ascending else 'Top'} {n} by {col}",
                    color=col, color_continuous_scale="Viridis")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        
        return {
            "result": sorted_df,
            "figure": fig,
            "answer": f"**{'Bottom' if ascending else 'Top'} {n}** rows by **{col}**:"
        }

    # ==================== VISUALIZE ====================
    def _execute_visualize(self, plan: dict) -> dict:
        chart_type = plan.get("chart") or "auto"
        x_col = plan.get("x")
        y_col = plan.get("y")
        
        # Auto-select columns if not specified
        if not x_col:
            x_col = self.categorical_cols[0] if self.categorical_cols else (self.numeric_cols[0] if self.numeric_cols else None)
        
        if not y_col and chart_type not in ["histogram", "pie", "heatmap"]:
            y_col = self.numeric_cols[0] if self.numeric_cols else None
        
        # Validate columns
        if x_col and x_col not in self.df.columns:
            return {"result": None, "figure": None, "answer": f"Column '{x_col}' not found."}
        
        if y_col and y_col not in self.df.columns:
            return {"result": None, "figure": None, "answer": f"Column '{y_col}' not found."}
        
        # Auto-detect chart type
        if chart_type == "auto":
            chart_type = self._auto_select_chart(x_col, y_col)
        
        # Generate chart
        fig = None
        title = ""
        
        if chart_type == "heatmap":
            return self._execute_meta({"operation": "correlation"})
        
        elif chart_type == "histogram":
            col = x_col or (self.numeric_cols[0] if self.numeric_cols else None)
            if col:
                fig = px.histogram(self.df, x=col, title=f"Distribution of {col}",
                                  color_discrete_sequence=["#8b5cf6"])
                title = f"Distribution of {col}"
        
        elif chart_type == "pie":
            col = x_col or (self.categorical_cols[0] if self.categorical_cols else None)
            if col:
                value_counts = self.df[col].value_counts().head(10)
                fig = px.pie(values=value_counts.values, names=value_counts.index,
                            title=f"Distribution of {col}")
                title = f"Distribution of {col}"
        
        elif chart_type == "bar":
            if x_col and y_col:
                grouped = self.df.groupby(x_col)[y_col].sum().reset_index().sort_values(y_col, ascending=False).head(15)
                fig = px.bar(grouped, x=x_col, y=y_col, title=f"{y_col} by {x_col}",
                            color=y_col, color_continuous_scale="Viridis")
                title = f"{y_col} by {x_col}"
            elif x_col:
                value_counts = self.df[x_col].value_counts().head(15)
                fig = px.bar(x=value_counts.index, y=value_counts.values,
                            title=f"Count of {x_col}", color=value_counts.values,
                            color_continuous_scale="Viridis")
                title = f"Count of {x_col}"
        
        elif chart_type == "line":
            if x_col and y_col:
                fig = px.line(self.df.sort_values(x_col), x=x_col, y=y_col,
                             title=f"{y_col} over {x_col}", markers=True)
                title = f"{y_col} over {x_col}"
        
        elif chart_type == "scatter":
            if x_col and y_col:
                fig = px.scatter(self.df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}",
                                color_discrete_sequence=["#8b5cf6"])
                title = f"{y_col} vs {x_col}"
        
        elif chart_type == "box":
            col = y_col or x_col or (self.numeric_cols[0] if self.numeric_cols else None)
            group = x_col if x_col in self.categorical_cols else None
            if col:
                fig = px.box(self.df, x=group, y=col, title=f"Box Plot of {col}",
                            color=group)
                title = f"Box Plot of {col}"
        
        if fig:
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            return {
                "result": None,
                "figure": fig,
                "answer": f"📊 **{title}**"
            }
        
        return {
            "result": None,
            "figure": None,
            "answer": "Could not create the requested visualization."
        }

    def _auto_select_chart(self, x_col: str, y_col: str) -> str:
        """Auto-select best chart type based on column types"""
        if not x_col:
            return "histogram" if self.numeric_cols else "bar"
        
        x_numeric = x_col in self.numeric_cols
        y_numeric = y_col in self.numeric_cols if y_col else False
        
        if not y_col:
            return "histogram" if x_numeric else "pie"
        
        if x_numeric and y_numeric:
            return "scatter"
        elif not x_numeric and y_numeric:
            return "bar"
        else:
            return "bar"

    # ==================== FILTER ====================
    def _execute_filter(self, plan: dict) -> dict:
        filter_cond = plan.get("filter")
        n = plan.get("n") or 20
        
        if not filter_cond or isinstance(filter_cond, str):
            # Fallback for unparsed filters
            return {
                "result": self.df.head(n),
                "figure": None,
                "answer": "Here's a sample of the data:"
            }
        
        # Check if it's a structured filter condition
        if isinstance(filter_cond, dict) and "column" in filter_cond:
            filter_col = filter_cond.get("column")
            filter_op = filter_cond.get("operator", "==")
            filter_val = filter_cond.get("value")
            
            if filter_col and filter_col in self.df.columns:
                # Apply the filter
                if filter_op == "==" or filter_op == "=":
                    filtered_df = self.df[self.df[filter_col] == filter_val]
                elif filter_op == "!=":
                    filtered_df = self.df[self.df[filter_col] != filter_val]
                elif filter_op == ">":
                    filtered_df = self.df[self.df[filter_col] > filter_val]
                elif filter_op == "<":
                    filtered_df = self.df[self.df[filter_col] < filter_val]
                elif filter_op == ">=":
                    filtered_df = self.df[self.df[filter_col] >= filter_val]
                elif filter_op == "<=":
                    filtered_df = self.df[self.df[filter_col] <= filter_val]
                else:
                    filtered_df = self.df[self.df[filter_col] == filter_val]
                
                count = len(filtered_df)
                
                if count == 0:
                    return {
                        "result": None,
                        "figure": None,
                        "answer": f"No records found where **{filter_col} = {filter_val}**"
                    }
                
                return {
                    "result": filtered_df.head(n),
                    "figure": None,
                    "answer": f"Found **{count:,}** records where **{filter_col} = {filter_val}**. Showing first {min(n, count)}:"
                }
        
        # Fallback
        return {
            "result": self.df.head(n),
            "figure": None,
            "answer": "Here's a sample of the data:"
        }

    # ==================== CORRELATION WITH COLUMN ====================
    def _execute_correlation_with(self, plan: dict) -> dict:
        """Show what correlates with a specific column"""
        target_col = plan.get("x")
        n = plan.get("n") or 10
        
        if not target_col or target_col not in self.df.columns:
            # Try to find price column
            for col in self.numeric_cols:
                if 'price' in col.lower():
                    target_col = col
                    break
            if not target_col:
                target_col = self.numeric_cols[0] if self.numeric_cols else None
        
        if not target_col or target_col not in self.numeric_cols:
            return {
                "result": None,
                "figure": None,
                "answer": "Could not find a numeric column to analyze correlations."
            }
        
        # Calculate correlations with target column
        correlations = {}
        for col in self.numeric_cols:
            if col != target_col:
                corr = self.df[target_col].corr(self.df[col])
                if not pd.isna(corr):
                    correlations[col] = corr
        
        # Sort by absolute correlation value
        sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:n]
        
        if not sorted_corr:
            return {
                "result": None,
                "figure": None,
                "answer": f"No correlations found for {target_col}."
            }
        
        # Create DataFrame for display
        corr_df = pd.DataFrame(sorted_corr, columns=['Column', 'Correlation'])
        corr_df['Strength'] = corr_df['Correlation'].abs().apply(
            lambda x: 'Strong' if x >= 0.7 else ('Moderate' if x >= 0.4 else 'Weak')
        )
        corr_df['Direction'] = corr_df['Correlation'].apply(
            lambda x: 'Positive' if x > 0 else 'Negative'
        )
        
        # Create bar chart
        fig = px.bar(
            corr_df, 
            x='Column', 
            y='Correlation',
            color='Correlation',
            color_continuous_scale='RdBu_r',
            title=f'Correlations with {target_col}'
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
        
        # Build answer text
        answer_parts = [f"**What correlates with {target_col}:**\n"]
        for _, row in corr_df.head(5).iterrows():
            corr_val = row['Correlation']
            strength = row['Strength']
            direction = row['Direction']
            emoji = "📈" if corr_val > 0 else "📉"
            answer_parts.append(f"{emoji} **{row['Column']}**: {corr_val:.3f} ({strength} {direction})")
        
        # Add interpretation
        top_col = sorted_corr[0][0]
        top_val = sorted_corr[0][1]
        if abs(top_val) >= 0.5:
            interpretation = f"\n\n💡 **Insight:** {target_col} has the strongest relationship with {top_col} ({top_val:.2f})"
            if top_val > 0:
                interpretation += f". Higher {top_col} tends to mean higher {target_col}."
            else:
                interpretation += f". Higher {top_col} tends to mean lower {target_col}."
            answer_parts.append(interpretation)
        
        return {
            "result": corr_df,
            "figure": fig,
            "answer": "\n".join(answer_parts)
        }

    # ==================== CORRELATION BETWEEN TWO COLUMNS ====================
    def _execute_correlation_pair(self, plan: dict) -> dict:
        """Show correlation between two specific columns"""
        col1 = plan.get("x")
        col2 = plan.get("y")
        
        if not col1 or not col2:
            return {
                "result": None,
                "figure": None,
                "answer": "Please specify two columns to analyze."
            }
        
        if col1 not in self.df.columns or col2 not in self.df.columns:
            return {
                "result": None,
                "figure": None,
                "answer": f"One or both columns not found: {col1}, {col2}"
            }
        
        # Check if both are numeric
        if col1 not in self.numeric_cols or col2 not in self.numeric_cols:
            return {
                "result": None,
                "figure": None,
                "answer": f"Both columns must be numeric for correlation analysis."
            }
        
        # Calculate correlation
        corr = self.df[col1].corr(self.df[col2])
        
        # Determine strength and direction
        abs_corr = abs(corr)
        if abs_corr >= 0.7:
            strength = "strong"
        elif abs_corr >= 0.4:
            strength = "moderate"
        elif abs_corr >= 0.2:
            strength = "weak"
        else:
            strength = "very weak/no"
        
        direction = "positive" if corr > 0 else "negative"
        
        # Create scatter plot
        sample_df = self.df.sample(min(1000, len(self.df)))  # Sample for performance
        fig = px.scatter(
            sample_df,
            x=col1,
            y=col2,
            title=f'{col1} vs {col2} (r = {corr:.3f})',
            trendline="ols",
            opacity=0.6
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        
        # Build answer
        emoji = "📈" if corr > 0 else "📉"
        answer = f"""**Relationship between {col1} and {col2}:**

{emoji} **Correlation coefficient:** {corr:.3f}

**Interpretation:** There is a **{strength} {direction}** relationship between {col1} and {col2}.
"""
        
        if corr > 0.3:
            answer += f"\n💡 As {col1} increases, {col2} tends to increase."
        elif corr < -0.3:
            answer += f"\n💡 As {col1} increases, {col2} tends to decrease."
        else:
            answer += f"\n💡 There is no strong linear relationship between these variables."
        
        return {
            "result": corr,
            "figure": fig,
            "answer": answer
        }
