# 📊 DataTalk: Conversational Data Analysis & Auto-Visualization System

<div align="center">

![DataTalk Banner](https://img.shields.io/badge/DataTalk-AI%20Data%20Analyst-8b5cf6?style=for-the-badge)

[![Python](https://img.shields.io/badge/Python-3.9+-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-ff4b4b?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Pandas](https://img.shields.io/badge/Pandas-2.1+-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Plotly](https://img.shields.io/badge/Plotly-5.18+-3f4f75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com)
[![Groq](https://img.shields.io/badge/Groq-Llama_3-orange?style=flat-square)](https://groq.com)

**Your AI-powered data analysis companion. Upload datasets and ask questions in natural language.**

[🚀 Live Demo](#deployment) · [📖 Documentation](#usage-guide) · [🐛 Report Bug](issues)

</div>

---

## ✨ Features

### 🏠 Introduction Page
- Beautiful landing page with feature overview
- Example queries to get started
- Quick navigation to all sections

### 📤 Data Upload
- Support for **CSV** and **Excel** files (.csv, .xlsx, .xls)
- Instant data preview and metadata display
- Column type detection and summary statistics
- Memory usage estimation

### 📊 EDA Dashboard
Comprehensive Exploratory Data Analysis with 5 tabs:

| Tab | Features |
|-----|----------|
| **Summary Statistics** | Descriptive stats, skewness, kurtosis for numeric columns |
| **Missing Values** | Visual report with bar charts, percentage analysis |
| **Correlations** | Interactive heatmap, top correlation pairs |
| **Distributions** | Histograms, pie charts, statistical tests |
| **Outliers** | IQR-based detection, box plots, outlier summary |

### 💬 Chat with Data (LLM-Powered)
- Natural language queries powered by **Groq's Llama 3**
- Automatic intent classification
- Smart code generation
- Real-time visualizations

**Example Questions:**
- "What is the average sales?"
- "Show monthly revenue trend"
- "Which region performed best?"
- "Plot sales vs profit"
- "Show correlation heatmap"

### 🎨 Auto Visualization Builder
- **9 Chart Types:** Bar, Line, Scatter, Histogram, Box, Pie, Area, Violin, Heatmap
- Interactive configuration panel
- Auto chart type suggestions
- Download as HTML

### ⚙️ Settings & Data Cleaning
- **Missing Value Handling:** Auto, Drop, Fill Mean/Median/Mode/Zero
- **Outlier Removal:** IQR-based with configurable threshold
- **Column Standardization:** Lowercase, underscore convention
- **Duplicate Detection:** One-click removal
- **Export Data:** CSV and Excel download
- **Reset to Original:** Undo all changes

### 👤 About Creator
- Project overview and technologies used
- Skills demonstrated
- Contact information

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd datatalk
```

2. **Create virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
# Create .env file and add your Groq API key
echo "GROQ_API_KEY=your_api_key_here" > .env
```

Or add to Streamlit secrets (`.streamlit/secrets.toml`):
```toml
GROQ_API_KEY = "your_api_key_here"
```

5. **Run the application**
```bash
streamlit run app.py
```

6. **Open in browser**
```
http://localhost:8501
```

---

## 📁 Project Structure

```
datatalk/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── ARCHITECTURE.md             # Technical documentation
│
├── utils/
│   ├── __init__.py            # Package initialization
│   ├── data_processor.py      # EDA & data cleaning functions
│   ├── visualizer.py          # Visualization engine (Plotly)
│   ├── llm_engine.py          # Main query processor
│   ├── planner.py             # LLM query planner
│   ├── executor.py            # Query execution engine
│   ├── llm_client.py          # Groq API client
│   └── query_planner_llm.py   # Alternative LLM planner
│
├── static/
│   └── styles.css             # Custom dark theme CSS
│
├── .streamlit/
│   └── config.toml            # Streamlit configuration
│
└── sample_data/
    └── sales_data.csv         # Sample dataset for testing
```

---

## 💡 Usage Guide

### 1. Upload Your Data
- Navigate to **📤 Upload Dataset**
- Drag and drop or click to upload CSV/Excel files
- View instant preview and column information

### 2. Explore with EDA Dashboard
- Navigate to **📊 EDA Dashboard**
- Explore 5 analysis tabs:
  - Summary statistics
  - Missing values analysis
  - Correlation heatmap
  - Distribution plots
  - Outlier detection

### 3. Chat with Your Data
- Navigate to **💬 Chat with Data**
- Ask questions in plain English:
  - "What is the average [column_name]?"
  - "Show the distribution of [column]"
  - "Plot [column1] vs [column2]"
  - "Which [category] has the highest [value]?"

### 4. Build Custom Visualizations
- Navigate to **🎨 Auto Visualization**
- Select chart type
- Choose X and Y axes
- Add color grouping (optional)
- Download as HTML

### 5. Clean Your Data
- Navigate to **⚙️ Settings**
- Handle missing values
- Remove outliers
- Standardize column names
- Export cleaned data

---

## 📊 Supported Chart Types

| Chart Type | Best For | Configuration |
|------------|----------|---------------|
| **Bar Chart** | Comparing categories | X: Category, Y: Value |
| **Line Chart** | Time series, trends | X: Time/Order, Y: Value |
| **Scatter Plot** | Relationships between variables | X: Numeric, Y: Numeric |
| **Histogram** | Distribution of numeric data | X: Numeric |
| **Box Plot** | Statistical distribution, outliers | X: Category (opt), Y: Numeric |
| **Pie Chart** | Part-to-whole relationships | X: Category, Y: Value (opt) |
| **Area Chart** | Cumulative trends | X: Time/Order, Y: Value |
| **Violin Plot** | Distribution comparison | X: Category (opt), Y: Numeric |
| **Heatmap** | Correlation matrices | Auto from numeric columns |

---

## 🔑 API Configuration

### Groq API (FREE!)

DataTalk uses Groq for ultra-fast LLM inference:

1. Get a **FREE** API key from [Groq Console](https://console.groq.com/keys)
2. Add to your environment:

**Option 1: Environment Variable**
```bash
export GROQ_API_KEY=your_api_key_here
```

**Option 2: .env File**
```
GROQ_API_KEY=your_api_key_here
```

**Option 3: Streamlit Secrets**
```toml
# .streamlit/secrets.toml
GROQ_API_KEY = "your_api_key_here"
```

**Why Groq?**
- ⚡ Ultra-fast inference (fastest LLM API available)
- 🆓 Generous free tier
- 🧠 Powered by Llama 3.1/3.3 models

**Note:** Basic features work without an API key using rule-based processing.

---

## 🌐 Deployment

### Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Add `GROQ_API_KEY` in the Secrets section
5. Deploy!

### Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t datatalk .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key datatalk
```

### Other Platforms

| Platform | Notes |
|----------|-------|
| **Render** | Use Streamlit template, add environment variables |
| **Railway** | Connect GitHub, auto-deploy |
| **AWS/GCP/Azure** | Container deployment recommended |
| **Heroku** | Use Procfile: `web: streamlit run app.py` |

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.9+** | Core programming language |
| **Streamlit** | Web application framework |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computing |
| **Plotly** | Interactive visualizations |
| **Groq (Llama 3)** | LLM for natural language processing |
| **SciPy** | Statistical analysis |

---

## 📝 Example Queries

### Descriptive Statistics
- "What is the average price?"
- "Show summary statistics"
- "What's the maximum value in [column]?"
- "Count of records by [category]"

### Trends & Time Analysis
- "Show monthly sales trend"
- "Year-over-year comparison"
- "Plot [value] over time"

### Comparisons
- "Which region performed best?"
- "Compare revenue across categories"
- "Show top 10 by [column]"

### Visualization Requests
- "Plot sales vs profit"
- "Bar chart for quantity per category"
- "Show distribution of age"
- "Correlation heatmap"

### Data Quality
- "Find missing values"
- "Show columns with outliers"
- "How many duplicates are there?"
- "What are the numeric columns?"

---

## 📊 Project Evaluation Metrics

This project demonstrates:

- ✅ Clean, modular code architecture
- ✅ Comprehensive EDA capabilities
- ✅ LLM integration with prompt engineering
- ✅ Interactive visualizations
- ✅ Data cleaning and preprocessing
- ✅ Modern, responsive UI
- ✅ Production-ready deployment setup

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

Created with ❤️ for the **GUVI | HCL DataTalk Capstone Project**

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

Built with [Streamlit](https://streamlit.io) • Powered by [Groq](https://groq.com)

</div>
