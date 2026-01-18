"""
DataTalk: Conversational Data Analysis & Auto-Visualization System
A comprehensive AI-powered data analysis platform
"""

import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go

from utils import LLMEngine, Visualizer, DataProcessor

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="DataTalk AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== LOAD CSS ====================
@st.cache_resource
def load_css():
    path = Path(__file__).parent / "static" / "styles.css"
    return path.read_text() if path.exists() else ""

st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

# ==================== FILE LOADERS ====================
@st.cache_data
def load_csv(file):
    return pd.read_csv(BytesIO(file.getvalue()))

@st.cache_data
def load_excel(file):
    return pd.read_excel(BytesIO(file.getvalue()))

# ==================== SESSION STATE ====================
def init_state():
    defaults = {
        "messages": [],
        "df": None,
        "original_df": None,
        "engine": None,
        "visualizer": None,
        "processor": None,
        "chart": None,
        "page": "💬 Chat with Data",
        "cleaning_applied": False,
        "theme": "dark"
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ==================== SIDEBAR ====================
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align: center; padding: 1rem 0;'>
            <h1 style='font-size: 1.8rem; margin: 0;'>📊 DataTalk AI</h1>
            <p style='color: #a1a1aa; margin: 0.5rem 0 0 0;'>AI-Powered Data Analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Navigation - simplified
        pages = [
            "💬 Chat with Data",
            "📊 EDA Dashboard",
            "🎨 Auto Visualization"
        ]
        
        selected_page = st.radio("Navigation", pages, label_visibility="collapsed")
        st.session_state.page = selected_page
        
        st.divider()
        
        # Dataset info if loaded
        if st.session_state.df is not None:
            st.markdown("### 📁 Dataset Info")
            df = st.session_state.df
            st.markdown(f"""
            - **Rows:** {len(df):,}
            - **Columns:** {len(df.columns)}
            - **Missing:** {df.isnull().sum().sum():,}
            """)
            
            # Option to clear data
            if st.button("🗑️ Clear Dataset", use_container_width=True):
                st.session_state.df = None
                st.session_state.original_df = None
                st.session_state.engine = None
                st.session_state.visualizer = None
                st.session_state.processor = None
                st.session_state.messages = []
                st.session_state.chart = None
                st.rerun()
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; padding: 1rem 0; color: #71717a; font-size: 0.85rem;'>
            Made by <strong style='color: #a78bfa;'>M Hari Prasad</strong>
        </div>
        """, unsafe_allow_html=True)

# ==================== PAGE: CHAT WITH DATA ====================
def render_chat():
    # If no data loaded, show upload interface
    if st.session_state.df is None:
        # Centered hero section
        st.markdown("""
        <div style='text-align: center; padding: 3rem 0 2rem 0;'>
            <h1 style='font-size: 3rem; font-weight: 700; background: linear-gradient(135deg, #8b5cf6 0%, #ec4899 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin-bottom: 0.5rem;'>
                💬 Chat with Your Data
            </h1>
            <p style='color: #a1a1aa; font-size: 1.2rem; margin-top: 0.5rem;'>
                Upload your dataset and start asking questions in natural language
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature highlights
        st.markdown("""
        <div style='display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; padding: 1rem 0 2rem 0;'>
            <div style='text-align: center;'>
                <span style='font-size: 2rem;'>📊</span>
                <p style='color: #a1a1aa; margin: 0.5rem 0 0 0; font-size: 0.9rem;'>Instant Analysis</p>
            </div>
            <div style='text-align: center;'>
                <span style='font-size: 2rem;'>🤖</span>
                <p style='color: #a1a1aa; margin: 0.5rem 0 0 0; font-size: 0.9rem;'>AI-Powered</p>
            </div>
            <div style='text-align: center;'>
                <span style='font-size: 2rem;'>📈</span>
                <p style='color: #a1a1aa; margin: 0.5rem 0 0 0; font-size: 0.9rem;'>Auto Visualizations</p>
            </div>
            <div style='text-align: center;'>
                <span style='font-size: 2rem;'>🔍</span>
                <p style='color: #a1a1aa; margin: 0.5rem 0 0 0; font-size: 0.9rem;'>Smart Insights</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # File uploader in main area - centered
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            MAX_FILE_SIZE_MB = 200
            MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024  # 200MB in bytes
            
            uploaded_file = st.file_uploader(
                "Drop your CSV or Excel file here",
                type=["csv", "xlsx", "xls"],
                help=f"Supported formats: CSV, Excel (.xlsx, .xls). Max size: {MAX_FILE_SIZE_MB}MB",
                key="chat_uploader"
            )
            
            if uploaded_file:
                # Check file size
                file_size = uploaded_file.size
                file_size_mb = file_size / (1024 * 1024)
                
                if file_size > MAX_FILE_SIZE_BYTES:
                    st.error(f"❌ File too large! **{file_size_mb:.1f}MB** exceeds the **{MAX_FILE_SIZE_MB}MB** limit.")
                    st.info("💡 Tip: Try reducing the dataset size or use a sample of your data.")
                    st.stop()
                
                # Warning for large files
                if file_size_mb > 50:
                    st.warning(f"⚠️ Large file detected ({file_size_mb:.1f}MB). Loading may take a moment...")
                
                with st.spinner(f"Loading dataset ({file_size_mb:.1f}MB)..."):
                    try:
                        if uploaded_file.name.endswith('.csv'):
                            df = load_csv(uploaded_file)
                        else:
                            df = load_excel(uploaded_file)
                        
                        # Row count validation
                        MAX_ROWS = 5_000_000  # 5 million rows max
                        if len(df) > MAX_ROWS:
                            st.error(f"❌ Dataset too large! **{len(df):,}** rows exceeds **{MAX_ROWS:,}** row limit.")
                            st.info("💡 Tip: Please use a sample of your data with fewer rows.")
                            st.stop()
                        
                        # Warning for large datasets
                        row_warning = ""
                        if len(df) > 1_000_000:
                            row_warning = "\n\n⚠️ Large dataset! Some operations may be slower."
                        
                        # Store in session state
                        st.session_state.df = df
                        st.session_state.original_df = df.copy()
                        st.session_state.engine = LLMEngine(df)
                        st.session_state.visualizer = Visualizer(df)
                        st.session_state.processor = DataProcessor(df)
                        st.session_state.cleaning_applied = False
                        
                        # Add welcome message with actual column examples
                        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
                        
                        # Pick example columns from actual data
                        example_num = numeric_cols[0] if numeric_cols else "column"
                        example_num2 = numeric_cols[1] if len(numeric_cols) > 1 else example_num
                        example_cat = categorical_cols[0] if categorical_cols else "category"
                        
                        st.session_state.messages = [{
                            "role": "assistant",
                            "content": f"""✅ **Dataset loaded successfully!**

📊 **{uploaded_file.name}** - {len(df):,} rows × {len(df.columns)} columns

**Columns:** {', '.join(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}{row_warning}

Ask me anything about your data! For example:
- "What is the average {example_num}?"
- "Show distribution of {example_num}"
- "Plot {example_num} vs {example_num2}"
- "Top 10 by {example_num}"
- "Count by {example_cat}"
- "Which {example_cat} has the highest {example_num}?"
"""
                        }]
                        
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"Error loading file: {str(e)}")
        
        # Example questions - styled cards
        st.markdown("""
        <div style='text-align: center; padding: 2rem 0 1rem 0;'>
            <h3 style='color: #fafafa; font-weight: 600;'>💡 What you can ask</h3>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #1e1e24 0%, #2d2d35 100%); border: 1px solid #3f3f46; border-radius: 12px; padding: 1.2rem; text-align: center; height: 140px;'>
                <span style='font-size: 1.8rem;'>📊</span>
                <p style='color: #fafafa; font-weight: 500; margin: 0.5rem 0 0.3rem 0;'>Statistics</p>
                <p style='color: #71717a; font-size: 0.8rem; margin: 0;'>"Average sales?"<br>"Median price?"</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #1e1e24 0%, #2d2d35 100%); border: 1px solid #3f3f46; border-radius: 12px; padding: 1.2rem; text-align: center; height: 140px;'>
                <span style='font-size: 1.8rem;'>📈</span>
                <p style='color: #fafafa; font-weight: 500; margin: 0.5rem 0 0.3rem 0;'>Visualize</p>
                <p style='color: #71717a; font-size: 0.8rem; margin: 0;'>"Plot X vs Y"<br>"Show distribution"</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #1e1e24 0%, #2d2d35 100%); border: 1px solid #3f3f46; border-radius: 12px; padding: 1.2rem; text-align: center; height: 140px;'>
                <span style='font-size: 1.8rem;'>🔍</span>
                <p style='color: #fafafa; font-weight: 500; margin: 0.5rem 0 0.3rem 0;'>Insights</p>
                <p style='color: #71717a; font-size: 0.8rem; margin: 0;'>"Correlations?"<br>"Find outliers"</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div style='background: linear-gradient(135deg, #1e1e24 0%, #2d2d35 100%); border: 1px solid #3f3f46; border-radius: 12px; padding: 1.2rem; text-align: center; height: 140px;'>
                <span style='font-size: 1.8rem;'>🏆</span>
                <p style='color: #fafafa; font-weight: 500; margin: 0.5rem 0 0.3rem 0;'>Compare</p>
                <p style='color: #71717a; font-size: 0.8rem; margin: 0;'>"Top 10 by sales"<br>"Best region?"</p>
            </div>
            """, unsafe_allow_html=True)
        
        return
    
    # Data is loaded - show chat interface
    df = st.session_state.df
    
    # Page header
    st.markdown("## 💬 Chat with Your Data")
    
    # Add custom CSS for sticky layout
    st.markdown("""
    <style>
    .chat-container {
        max-height: 60vh;
        overflow-y: auto;
        padding-right: 0.5rem;
    }
    .viz-container {
        position: sticky;
        top: 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.3, 1])
    
    with col1:
        # Data preview toggle
        with st.expander("📋 Data Preview", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)
        
        # Chat container with fixed height and scroll
        chat_container = st.container(height=500)
        
        with chat_container:
            # Display chat history
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    
                    # Display result DataFrame if present
                    if "result" in msg and msg["result"] is not None:
                        if isinstance(msg["result"], pd.DataFrame):
                            st.dataframe(msg["result"], use_container_width=True)
                        elif isinstance(msg["result"], (int, float)):
                            st.metric("Result", f"{msg['result']:,.2f}" if isinstance(msg["result"], float) else f"{msg['result']:,}")
        
        # Chat input
        if prompt := st.chat_input("Ask about your data..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.spinner("Analyzing..."):
                try:
                    result = st.session_state.engine.process(prompt)
                    
                    assistant_msg = {
                        "role": "assistant",
                        "content": result.get("answer", "I processed your request.")
                    }
                    
                    if result.get("result") is not None:
                        assistant_msg["result"] = result["result"]
                    
                    st.session_state.messages.append(assistant_msg)
                    
                    # Store visualization config
                    if result.get("visualization"):
                        st.session_state.chart = result["visualization"]
                    
                    # Show code if generated
                    if result.get("code"):
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"```python\n{result['code']}\n```"
                        })
                    
                except Exception as e:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Sorry, I encountered an error: {str(e)}"
                    })
            
            st.rerun()
    
    with col2:
        # Create a sticky visualization panel
        viz_container = st.container()
        
        with viz_container:
            # Show latest answer summary if available
            if len(st.session_state.messages) > 1:
                last_assistant_msg = None
                for msg in reversed(st.session_state.messages):
                    if msg["role"] == "assistant":
                        last_assistant_msg = msg
                        break
                
                if last_assistant_msg:
                    st.markdown("### 💬 Latest Answer")
                    with st.container():
                        # Show answer text (truncated if too long)
                        answer = last_assistant_msg.get("content", "")
                        if len(answer) > 300:
                            st.markdown(answer[:300] + "...")
                        else:
                            st.markdown(answer)
                        
                        # Show result if it's a simple value
                        if "result" in last_assistant_msg:
                            result = last_assistant_msg["result"]
                            if isinstance(result, (int, float)):
                                st.metric("Result", f"{result:,.2f}" if isinstance(result, float) else f"{result:,}")
                    st.markdown("---")
            
            st.markdown("### 📈 Visualization")
            
            if st.session_state.chart:
                cfg = st.session_state.chart
                if isinstance(cfg, go.Figure):
                    st.plotly_chart(cfg, use_container_width=True, key="main_chart")
                elif isinstance(cfg, dict):
                    try:
                        fig = st.session_state.visualizer.create_chart(**cfg)
                        st.plotly_chart(fig, use_container_width=True, key="main_chart")
                    except Exception as e:
                        st.error(f"Error creating chart: {e}")
            else:
                st.info("💡 Ask a visualization question to see charts here!")

# ==================== PAGE: EDA DASHBOARD ====================
def render_eda_dashboard():
    st.markdown("## 📊 Exploratory Data Analysis Dashboard")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload a dataset first in the Chat page!")
        return
    
    df = st.session_state.df
    processor = st.session_state.processor
    visualizer = st.session_state.visualizer
    
    # Tab navigation for EDA sections
    tabs = st.tabs(["📈 Summary Statistics", "🔢 Missing Values", "🔗 Correlations", "📊 Distributions", "⚠️ Outliers"])
    
    # -------- Tab 1: Summary Statistics --------
    with tabs[0]:
        st.markdown("### Summary Statistics")
        
        if processor.numeric_cols:
            st.markdown("#### Numeric Columns")
            numeric_summary = processor.get_numeric_summary()
            st.dataframe(numeric_summary, use_container_width=True)
        else:
            st.info("No numeric columns in the dataset.")
        
        if processor.categorical_cols:
            st.markdown("#### Categorical Columns Overview")
            cat_summaries = processor.get_categorical_summary()
            
            cols = st.columns(min(3, len(cat_summaries)))
            for i, (col_name, summary_df) in enumerate(cat_summaries.items()):
                with cols[i % 3]:
                    st.markdown(f"**{col_name}**")
                    st.dataframe(summary_df, use_container_width=True, height=250)
    
    # -------- Tab 2: Missing Values --------
    with tabs[1]:
        st.markdown("### Missing Values Analysis")
        
        missing_df = processor.get_missing_values()
        
        if len(missing_df) == 0:
            st.success("✅ No missing values in the dataset!")
        else:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### Missing Values Report")
                st.dataframe(missing_df, use_container_width=True)
            
            with col2:
                st.markdown("#### Missing Values Chart")
                if len(missing_df) > 0:
                    fig = px.bar(
                        missing_df,
                        x='Column',
                        y='Missing Count',
                        color='Missing %',
                        color_continuous_scale='Reds',
                        title='Missing Values by Column'
                    )
                    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                    st.plotly_chart(fig, use_container_width=True)
    
    # -------- Tab 3: Correlations --------
    with tabs[2]:
        st.markdown("### Correlation Analysis")
        
        if len(processor.numeric_cols) < 2:
            st.info("Need at least 2 numeric columns for correlation analysis.")
        else:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("#### Correlation Heatmap")
                corr_matrix = processor.get_correlation_matrix()
                fig = visualizer.create_heatmap(corr_matrix, "Correlation Matrix")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Top Correlations")
                top_corr = processor.get_top_correlations(10)
                st.dataframe(top_corr, use_container_width=True, height=400)
    
    # -------- Tab 4: Distributions --------
    with tabs[3]:
        st.markdown("### Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if processor.numeric_cols:
                st.markdown("#### Numeric Column Distributions")
                selected_num = st.selectbox("Select numeric column:", processor.numeric_cols)
                if selected_num:
                    fig = visualizer.create_histogram(selected_num, title=f"Distribution of {selected_num}")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Distribution stats
                    stats = processor.get_distribution_stats(selected_num)
                    if "error" not in stats:
                        st.markdown("**Statistics:**")
                        # Format numbers compactly
                        def format_stat(val):
                            if abs(val) >= 1_000_000:
                                return f"{val/1_000_000:.1f}M"
                            elif abs(val) >= 100_000:
                                return f"{val/1_000:.0f}K"
                            elif abs(val) >= 1_000:
                                return f"{val/1_000:.1f}K"
                            elif abs(val) >= 1:
                                return f"{val:.1f}"
                            else:
                                return f"{val:.2f}"
                        
                        # Display stats in a more visible way
                        st.markdown(f"""
                        | Statistic | Value |
                        |-----------|-------|
                        | **Mean** | {format_stat(stats['mean'])} |
                        | **Median** | {format_stat(stats['median'])} |
                        | **Std Dev** | {format_stat(stats['std'])} |
                        | **Skewness** | {stats['skewness']:.2f} |
                        | **Min** | {format_stat(stats['min'])} |
                        | **Max** | {format_stat(stats['max'])} |
                        """)
        
        with col2:
            if processor.categorical_cols:
                st.markdown("#### Categorical Column Distributions")
                selected_cat = st.selectbox("Select categorical column:", processor.categorical_cols)
                if selected_cat:
                    fig = visualizer.create_pie_chart(selected_cat, title=f"Distribution of {selected_cat}")
                    st.plotly_chart(fig, use_container_width=True)
    
    # -------- Tab 5: Outliers --------
    with tabs[4]:
        st.markdown("### Outlier Detection (IQR Method)")
        
        if not processor.numeric_cols:
            st.info("No numeric columns available for outlier detection.")
        else:
            outliers_df = processor.get_all_outliers()
            
            if len(outliers_df) == 0:
                st.success("✅ No significant outliers detected!")
            else:
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("#### Outlier Summary")
                    st.dataframe(outliers_df, use_container_width=True)
                
                with col2:
                    st.markdown("#### Box Plot Analysis")
                    selected_col = st.selectbox("Select column for box plot:", processor.numeric_cols)
                    if selected_col:
                        fig = visualizer.create_box_plot(None, selected_col, title=f"Box Plot of {selected_col}")
                        st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE: AUTO VISUALIZATION ====================
def render_auto_viz():
    st.markdown("## 🎨 Auto Visualization Builder")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload a dataset first in the Chat page!")
        return
    
    df = st.session_state.df
    visualizer = st.session_state.visualizer
    processor = st.session_state.processor
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Chart Configuration")
        
        chart_types = ["bar", "line", "scatter", "histogram", "box", "pie", "area", "violin"]
        chart_type = st.selectbox("Chart Type", chart_types)
        
        all_cols = list(df.columns)
        numeric_cols = processor.numeric_cols
        cat_cols = processor.categorical_cols
        
        # X-axis
        if chart_type == "histogram":
            x_col = st.selectbox("Column", numeric_cols if numeric_cols else all_cols)
            y_col = None
        elif chart_type == "pie":
            x_col = st.selectbox("Category Column", cat_cols if cat_cols else all_cols)
            y_col = st.selectbox("Values Column (optional)", ["None"] + numeric_cols, index=0)
            y_col = None if y_col == "None" else y_col
        elif chart_type in ["box", "violin"]:
            x_col = st.selectbox("Group By (optional)", ["None"] + cat_cols, index=0)
            x_col = None if x_col == "None" else x_col
            y_col = st.selectbox("Numeric Column", numeric_cols if numeric_cols else all_cols)
        else:
            x_col = st.selectbox("X-axis", all_cols)
            y_col = st.selectbox("Y-axis", all_cols, index=min(1, len(all_cols)-1))
        
        # Color option
        color_col = st.selectbox("Color By (optional)", ["None"] + cat_cols, index=0)
        color_col = None if color_col == "None" else color_col
        
        # Title
        title = st.text_input("Chart Title", value=f"{chart_type.title()} Chart")
        
        generate_btn = st.button("🎨 Generate Chart", use_container_width=True, type="primary")
    
    with col2:
        st.markdown("### Chart Preview")
        
        if generate_btn:
            try:
                # Create chart based on type
                if chart_type == "bar":
                    fig = visualizer.create_bar_chart(x_col, y_col, title=title, color_col=color_col)
                elif chart_type == "line":
                    fig = visualizer.create_line_chart(x_col, y_col, title=title, color_col=color_col)
                elif chart_type == "scatter":
                    fig = visualizer.create_scatter_plot(x_col, y_col, title=title, color_col=color_col)
                elif chart_type == "histogram":
                    fig = visualizer.create_histogram(x_col, title=title, color_col=color_col)
                elif chart_type == "box":
                    fig = visualizer.create_box_plot(x_col, y_col, title=title)
                elif chart_type == "pie":
                    fig = visualizer.create_pie_chart(x_col, y_col, title=title)
                elif chart_type == "area":
                    fig = visualizer.create_area_chart(x_col, y_col, title=title, color_col=color_col)
                elif chart_type == "violin":
                    fig = visualizer.create_violin_plot(x_col, y_col, title=title)
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Download options
                st.download_button(
                    "📥 Download as HTML",
                    fig.to_html(),
                    file_name=f"{title.replace(' ', '_')}.html",
                    mime="text/html",
                    use_container_width=True
                )
                
            except Exception as e:
                st.error(f"Error generating chart: {str(e)}")
        else:
            st.info("👈 Configure your chart and click 'Generate Chart'")
    
    # Chart type guide
    st.markdown("---")
    st.markdown("### 📚 Chart Type Guide")
    
    guide_cols = st.columns(4)
    guides = [
        ("📊 Bar", "Compare categories"),
        ("📈 Line", "Trends over time"),
        ("🔵 Scatter", "Variable relationships"),
        ("📉 Histogram", "Data distribution"),
        ("📦 Box", "Statistics & outliers"),
        ("🥧 Pie", "Part-to-whole"),
        ("🏔️ Area", "Cumulative trends"),
        ("🎻 Violin", "Distribution comparison"),
    ]
    
    for i, (title, desc) in enumerate(guides):
        with guide_cols[i % 4]:
            st.markdown(f"**{title}**")
            st.caption(desc)

# ==================== MAIN ====================
def main():
    init_state()
    render_sidebar()
    
    # Route to appropriate page
    page = st.session_state.page
    
    if page == "💬 Chat with Data":
        render_chat()
    elif page == "📊 EDA Dashboard":
        render_eda_dashboard()
    elif page == "🎨 Auto Visualization":
        render_auto_viz()

if __name__ == "__main__":
    main()
