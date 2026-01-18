"""
DataTalk - Visualization Engine
Auto-selects best chart types and generates interactive visualizations
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Any, Optional


class Visualizer:
    """Handles all visualization operations for DataTalk"""
    
    # Color palette - Modern, vibrant colors
    COLORS = [
        "#6366f1",  # Indigo
        "#8b5cf6",  # Violet
        "#ec4899",  # Pink
        "#f43f5e",  # Rose
        "#f97316",  # Orange
        "#eab308",  # Yellow
        "#22c55e",  # Green
        "#14b8a6",  # Teal
        "#06b6d4",  # Cyan
        "#3b82f6",  # Blue
    ]
    
    # Dark theme template
    TEMPLATE = "plotly_dark"
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def _get_base_layout(self, title: str = "") -> Dict:
        """Get base layout configuration"""
        return {
            "template": self.TEMPLATE,
            "title": {
                "text": title,
                "font": {"size": 18, "color": "#e2e8f0"},
                "x": 0.5,
                "xanchor": "center"
            },
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#cbd5e1"},
            "margin": {"l": 60, "r": 40, "t": 60, "b": 60},
            "legend": {
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"color": "#cbd5e1"}
            }
        }
    
    def auto_select_chart(self, x_col: str, y_col: Optional[str] = None, 
                          intent: str = "explore") -> str:
        """
        Automatically select the best chart type based on data characteristics
        
        Args:
            x_col: Primary column
            y_col: Secondary column (optional)
            intent: User's intent (trend, compare, distribute, correlate)
        
        Returns:
            Chart type string
        """
        x_dtype = self.df[x_col].dtype
        x_unique = self.df[x_col].nunique()
        
        # Single column analysis
        if y_col is None:
            if np.issubdtype(x_dtype, np.number):
                return "histogram"
            elif x_unique <= 10:
                return "pie"
            else:
                return "bar"
        
        # Two column analysis
        y_dtype = self.df[y_col].dtype
        y_unique = self.df[y_col].nunique()
        
        x_is_numeric = np.issubdtype(x_dtype, np.number)
        y_is_numeric = np.issubdtype(y_dtype, np.number)
        x_is_datetime = np.issubdtype(x_dtype, np.datetime64)
        
        # Time series
        if x_is_datetime and y_is_numeric:
            return "line"
        
        # Both numeric - scatter or line
        if x_is_numeric and y_is_numeric:
            if intent == "trend":
                return "line"
            elif intent == "correlate":
                return "scatter"
            else:
                return "scatter"
        
        # Categorical vs Numeric
        if not x_is_numeric and y_is_numeric:
            if x_unique <= 15:
                return "bar"
            else:
                return "box"
        
        # Numeric vs Categorical
        if x_is_numeric and not y_is_numeric:
            if y_unique <= 10:
                return "box"
            else:
                return "histogram"
        
        # Both categorical
        return "bar"
    
    def create_bar_chart(self, x_col: str, y_col: Optional[str] = None, 
                         title: str = "", orientation: str = "v",
                         color_col: Optional[str] = None) -> go.Figure:
        """Create a bar chart"""
        if y_col is None:
            # Value counts
            data = self.df[x_col].value_counts().head(15).reset_index()
            data.columns = [x_col, 'count']
            y_col = 'count'
        else:
            data = self.df
        
        fig = px.bar(
            data,
            x=x_col if orientation == "v" else y_col,
            y=y_col if orientation == "v" else x_col,
            color=color_col,
            orientation=orientation,
            color_discrete_sequence=self.COLORS,
            title=title or f"{y_col} by {x_col}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"{y_col} by {x_col}"))
        fig.update_traces(marker_line_width=0)
        
        return fig
    
    def create_line_chart(self, x_col: str, y_col: str, 
                          title: str = "", color_col: Optional[str] = None,
                          markers: bool = True) -> go.Figure:
        """Create a line chart"""
        fig = px.line(
            self.df.sort_values(x_col),
            x=x_col,
            y=y_col,
            color=color_col,
            markers=markers,
            color_discrete_sequence=self.COLORS,
            title=title or f"{y_col} over {x_col}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"{y_col} over {x_col}"))
        fig.update_traces(line_width=2.5)
        
        return fig
    
    def create_scatter_plot(self, x_col: str, y_col: str, 
                            title: str = "", color_col: Optional[str] = None,
                            size_col: Optional[str] = None,
                            trendline: bool = False) -> go.Figure:
        """Create a scatter plot"""
        fig = px.scatter(
            self.df,
            x=x_col,
            y=y_col,
            color=color_col,
            size=size_col,
            trendline="ols" if trendline else None,
            color_discrete_sequence=self.COLORS,
            title=title or f"{y_col} vs {x_col}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"{y_col} vs {x_col}"))
        fig.update_traces(marker={"size": 10, "opacity": 0.7})
        
        return fig
    
    def create_histogram(self, column: str, bins: int = 30, 
                         title: str = "", color_col: Optional[str] = None) -> go.Figure:
        """Create a histogram"""
        fig = px.histogram(
            self.df,
            x=column,
            nbins=bins,
            color=color_col,
            color_discrete_sequence=self.COLORS,
            title=title or f"Distribution of {column}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"Distribution of {column}"))
        fig.update_traces(marker_line_width=1, marker_line_color="rgba(255,255,255,0.3)")
        
        return fig
    
    def create_box_plot(self, x_col: Optional[str], y_col: str, 
                        title: str = "") -> go.Figure:
        """Create a box plot"""
        fig = px.box(
            self.df,
            x=x_col,
            y=y_col,
            color=x_col,
            color_discrete_sequence=self.COLORS,
            title=title or f"Distribution of {y_col}" + (f" by {x_col}" if x_col else "")
        )
        
        fig.update_layout(**self._get_base_layout(
            title or f"Distribution of {y_col}" + (f" by {x_col}" if x_col else "")
        ))
        
        return fig
    
    def create_pie_chart(self, column: str, values_col: Optional[str] = None,
                         title: str = "", top_n: int = 10) -> go.Figure:
        """Create a pie chart"""
        if values_col:
            data = self.df.groupby(column)[values_col].sum().nlargest(top_n).reset_index()
        else:
            data = self.df[column].value_counts().head(top_n).reset_index()
            data.columns = [column, 'count']
            values_col = 'count'
        
        fig = px.pie(
            data,
            names=column,
            values=values_col,
            color_discrete_sequence=self.COLORS,
            title=title or f"Distribution of {column}",
            hole=0.4  # Donut chart
        )
        
        fig.update_layout(**self._get_base_layout(title or f"Distribution of {column}"))
        fig.update_traces(textposition='inside', textinfo='percent+label')
        
        return fig
    
    def create_heatmap(self, correlation_matrix: pd.DataFrame, 
                       title: str = "Correlation Heatmap") -> go.Figure:
        """Create a correlation heatmap"""
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.index,
            colorscale="RdBu_r",
            zmid=0,
            text=np.round(correlation_matrix.values, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
            hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>"
        ))
        
        fig.update_layout(**self._get_base_layout(title))
        fig.update_layout(
            xaxis={"tickangle": 45},
            height=500
        )
        
        return fig
    
    def create_area_chart(self, x_col: str, y_col: str, 
                          title: str = "", color_col: Optional[str] = None) -> go.Figure:
        """Create an area chart"""
        fig = px.area(
            self.df.sort_values(x_col),
            x=x_col,
            y=y_col,
            color=color_col,
            color_discrete_sequence=self.COLORS,
            title=title or f"{y_col} over {x_col}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"{y_col} over {x_col}"))
        
        return fig
    
    def create_violin_plot(self, x_col: Optional[str], y_col: str, 
                           title: str = "") -> go.Figure:
        """Create a violin plot"""
        fig = px.violin(
            self.df,
            x=x_col,
            y=y_col,
            color=x_col,
            box=True,
            color_discrete_sequence=self.COLORS,
            title=title or f"Distribution of {y_col}" + (f" by {x_col}" if x_col else "")
        )
        
        fig.update_layout(**self._get_base_layout(
            title or f"Distribution of {y_col}" + (f" by {x_col}" if x_col else "")
        ))
        
        return fig
    
    def create_treemap(self, path_cols: List[str], values_col: str,
                       title: str = "") -> go.Figure:
        """Create a treemap"""
        fig = px.treemap(
            self.df,
            path=path_cols,
            values=values_col,
            color_discrete_sequence=self.COLORS,
            title=title or f"Treemap of {values_col}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"Treemap of {values_col}"))
        
        return fig
    
    def create_sunburst(self, path_cols: List[str], values_col: str,
                        title: str = "") -> go.Figure:
        """Create a sunburst chart"""
        fig = px.sunburst(
            self.df,
            path=path_cols,
            values=values_col,
            color_discrete_sequence=self.COLORS,
            title=title or f"Sunburst of {values_col}"
        )
        
        fig.update_layout(**self._get_base_layout(title or f"Sunburst of {values_col}"))
        
        return fig
    
    def create_distribution_grid(self, columns: List[str], 
                                  title: str = "Distribution Analysis") -> go.Figure:
        """Create a grid of distributions for multiple columns"""
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, 
            cols=n_cols,
            subplot_titles=columns
        )
        
        for i, col in enumerate(columns):
            row = i // n_cols + 1
            col_idx = i % n_cols + 1
            
            if np.issubdtype(self.df[col].dtype, np.number):
                fig.add_trace(
                    go.Histogram(x=self.df[col], name=col, 
                                marker_color=self.COLORS[i % len(self.COLORS)]),
                    row=row, col=col_idx
                )
            else:
                value_counts = self.df[col].value_counts().head(10)
                fig.add_trace(
                    go.Bar(x=value_counts.index, y=value_counts.values, name=col,
                          marker_color=self.COLORS[i % len(self.COLORS)]),
                    row=row, col=col_idx
                )
        
        fig.update_layout(**self._get_base_layout(title))
        fig.update_layout(
            height=300 * n_rows,
            showlegend=False
        )
        
        return fig
    
    def create_chart(self, chart_type: str, **kwargs) -> go.Figure:
        """
        Factory method to create charts based on type
        
        Args:
            chart_type: Type of chart (bar, line, scatter, histogram, box, pie, heatmap)
            **kwargs: Arguments specific to the chart type
        """
        chart_methods = {
            "bar": self.create_bar_chart,
            "line": self.create_line_chart,
            "scatter": self.create_scatter_plot,
            "histogram": self.create_histogram,
            "box": self.create_box_plot,
            "pie": self.create_pie_chart,
            "area": self.create_area_chart,
            "violin": self.create_violin_plot,
        }
        
        if chart_type not in chart_methods:
            raise ValueError(f"Unknown chart type: {chart_type}")
        
        return chart_methods[chart_type](**kwargs)
    
    def get_eda_dashboard_figures(self) -> Dict[str, go.Figure]:
        """Generate all figures for EDA dashboard"""
        figures = {}
        
        # Numeric distributions
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            figures["distributions"] = self.create_distribution_grid(
                numeric_cols[:6], 
                "Numeric Column Distributions"
            )
        
        # Correlation heatmap
        if len(numeric_cols) >= 2:
            corr_matrix = self.df[numeric_cols].corr()
            figures["correlation"] = self.create_heatmap(corr_matrix)
        
        # Categorical distributions
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            figures["categorical"] = self.create_distribution_grid(
                cat_cols[:6],
                "Categorical Column Distributions"
            )
        
        return figures

