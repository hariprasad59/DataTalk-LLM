"""
DataTalk - Data Processor
Handles data cleaning, EDA, and analysis operations
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from scipy import stats


class DataProcessor:
    """Handles all data processing, cleaning, and EDA operations"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._numeric_cols = None
        self._categorical_cols = None
        self._datetime_cols = None
    
    # ==================== COLUMN PROPERTIES ====================
    @property
    def numeric_cols(self) -> List[str]:
        """Get numeric columns (cached)"""
        if self._numeric_cols is None:
            self._numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        return self._numeric_cols
    
    @property
    def categorical_cols(self) -> List[str]:
        """Get categorical columns (cached)"""
        if self._categorical_cols is None:
            self._categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        return self._categorical_cols
    
    @property
    def datetime_cols(self) -> List[str]:
        """Get datetime columns (cached)"""
        if self._datetime_cols is None:
            self._datetime_cols = self.df.select_dtypes(include=['datetime64']).columns.tolist()
        return self._datetime_cols
    
    # ==================== DATA SUMMARY ====================
    def get_data_summary(self) -> Dict[str, Any]:
        """Get comprehensive data summary"""
        return {
            "rows": len(self.df),
            "columns": len(self.df.columns),
            "numeric_columns": len(self.numeric_cols),
            "categorical_columns": len(self.categorical_cols),
            "datetime_columns": len(self.datetime_cols),
            "total_missing": int(self.df.isnull().sum().sum()),
            "total_duplicates": int(self.df.duplicated().sum()),
            "memory_usage": f"{self.df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB"
        }
    
    def get_column_info(self) -> pd.DataFrame:
        """Get detailed column information"""
        info_data = []
        for col in self.df.columns:
            col_data = self.df[col]
            info = {
                "Column": col,
                "Type": str(col_data.dtype),
                "Non-Null": int(col_data.count()),
                "Null": int(col_data.isnull().sum()),
                "Null %": f"{col_data.isnull().sum() / len(self.df) * 100:.1f}%",
                "Unique": int(col_data.nunique()),
                "Sample": str(col_data.dropna().iloc[0]) if len(col_data.dropna()) > 0 else "N/A"
            }
            info_data.append(info)
        return pd.DataFrame(info_data)
    
    # ==================== NUMERIC ANALYSIS ====================
    def get_numeric_summary(self) -> pd.DataFrame:
        """Get summary statistics for numeric columns"""
        if not self.numeric_cols:
            return pd.DataFrame()
        
        summary = self.df[self.numeric_cols].describe().T
        summary['skewness'] = self.df[self.numeric_cols].skew()
        summary['kurtosis'] = self.df[self.numeric_cols].kurtosis()
        summary = summary.round(2)
        return summary
    
    def get_correlation_matrix(self) -> pd.DataFrame:
        """Get correlation matrix for numeric columns"""
        if len(self.numeric_cols) < 2:
            return pd.DataFrame()
        return self.df[self.numeric_cols].corr().round(3)
    
    # ==================== CATEGORICAL ANALYSIS ====================
    def get_categorical_summary(self) -> Dict[str, pd.DataFrame]:
        """Get value counts for categorical columns"""
        summaries = {}
        for col in self.categorical_cols:
            value_counts = self.df[col].value_counts().head(10).reset_index()
            value_counts.columns = [col, 'Count']
            value_counts['Percentage'] = (value_counts['Count'] / len(self.df) * 100).round(1).astype(str) + '%'
            summaries[col] = value_counts
        return summaries
    
    # ==================== MISSING VALUES ====================
    def get_missing_values(self) -> pd.DataFrame:
        """Get detailed missing values report"""
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing Count': missing.values,
            'Missing %': missing_pct.values
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        return missing_df.reset_index(drop=True)
    
    def handle_missing_values(self, strategy: str = 'auto') -> pd.DataFrame:
        """
        Handle missing values with different strategies
        
        Args:
            strategy: 'auto', 'drop_rows', 'drop_cols', 'fill_mean', 'fill_median', 
                     'fill_mode', 'fill_zero', 'fill_forward', 'fill_backward'
        """
        df = self.df.copy()
        
        if strategy == 'drop_rows':
            df = df.dropna()
        elif strategy == 'drop_cols':
            df = df.dropna(axis=1)
        elif strategy == 'fill_zero':
            df = df.fillna(0)
        elif strategy == 'fill_forward':
            df = df.ffill()
        elif strategy == 'fill_backward':
            df = df.bfill()
        elif strategy in ['fill_mean', 'fill_median', 'fill_mode', 'auto']:
            for col in df.columns:
                if df[col].isnull().any():
                    if col in self.numeric_cols:
                        if strategy == 'fill_mean' or strategy == 'auto':
                            df[col] = df[col].fillna(df[col].mean())
                        elif strategy == 'fill_median':
                            df[col] = df[col].fillna(df[col].median())
                        elif strategy == 'fill_mode':
                            df[col] = df[col].fillna(df[col].mode().iloc[0] if len(df[col].mode()) > 0 else df[col].mean())
                    else:
                        # Categorical columns - fill with mode
                        mode_val = df[col].mode()
                        if len(mode_val) > 0:
                            df[col] = df[col].fillna(mode_val.iloc[0])
        
        return df
    
    # ==================== OUTLIER DETECTION ====================
    def detect_outliers_iqr(self, column: str, threshold: float = 1.5) -> Dict[str, Any]:
        """
        Detect outliers using IQR method
        
        Args:
            column: Column name to analyze
            threshold: IQR multiplier (default 1.5)
        
        Returns:
            Dictionary with outlier information
        """
        if column not in self.numeric_cols:
            return {"error": f"'{column}' is not a numeric column"}
        
        data = self.df[column].dropna()
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        
        return {
            "column": column,
            "Q1": round(Q1, 2),
            "Q3": round(Q3, 2),
            "IQR": round(IQR, 2),
            "lower_bound": round(lower_bound, 2),
            "upper_bound": round(upper_bound, 2),
            "outlier_count": len(outliers),
            "outlier_percentage": round(len(outliers) / len(data) * 100, 2),
            "outlier_indices": outliers.index.tolist()
        }
    
    def get_all_outliers(self, threshold: float = 1.5) -> pd.DataFrame:
        """Get outlier summary for all numeric columns"""
        outlier_data = []
        for col in self.numeric_cols:
            result = self.detect_outliers_iqr(col, threshold)
            if "error" not in result:
                outlier_data.append({
                    "Column": col,
                    "Lower Bound": result["lower_bound"],
                    "Upper Bound": result["upper_bound"],
                    "Outlier Count": result["outlier_count"],
                    "Outlier %": f"{result['outlier_percentage']}%"
                })
        return pd.DataFrame(outlier_data)
    
    def remove_outliers(self, columns: Optional[List[str]] = None, threshold: float = 1.5) -> pd.DataFrame:
        """Remove outliers from specified columns using IQR method"""
        df = self.df.copy()
        cols_to_check = columns if columns else self.numeric_cols
        
        for col in cols_to_check:
            if col in self.numeric_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - threshold * IQR
                upper = Q3 + threshold * IQR
                df = df[(df[col] >= lower) & (df[col] <= upper)]
        
        return df
    
    # ==================== DATA CLEANING ====================
    def standardize_column_names(self) -> pd.DataFrame:
        """Standardize column names (lowercase, replace spaces with underscores)"""
        df = self.df.copy()
        df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace(r'[^a-z0-9_]', '', regex=True)
        return df
    
    def remove_duplicates(self) -> pd.DataFrame:
        """Remove duplicate rows"""
        return self.df.drop_duplicates()
    
    def auto_convert_dtypes(self) -> pd.DataFrame:
        """Automatically convert columns to appropriate data types"""
        df = self.df.copy()
        
        for col in df.columns:
            # Try to convert to datetime
            if df[col].dtype == 'object':
                try:
                    converted = pd.to_datetime(df[col], infer_datetime_format=True, errors='coerce')
                    if converted.notna().sum() / len(converted) > 0.5:  # If more than 50% can be converted
                        df[col] = converted
                        continue
                except:
                    pass
                
                # Try to convert to numeric
                try:
                    converted = pd.to_numeric(df[col], errors='coerce')
                    if converted.notna().sum() / len(converted) > 0.8:  # If more than 80% can be converted
                        df[col] = converted
                except:
                    pass
        
        return df
    
    # ==================== STATISTICAL TESTS ====================
    def get_distribution_stats(self, column: str) -> Dict[str, Any]:
        """Get distribution statistics for a numeric column"""
        if column not in self.numeric_cols:
            return {"error": f"'{column}' is not a numeric column"}
        
        data = self.df[column].dropna()
        
        # Normality test (Shapiro-Wilk for small samples, else use sample)
        sample = data.sample(min(5000, len(data)), random_state=42)
        stat, p_value = stats.shapiro(sample)
        
        return {
            "column": column,
            "mean": round(data.mean(), 2),
            "median": round(data.median(), 2),
            "std": round(data.std(), 2),
            "skewness": round(data.skew(), 2),
            "kurtosis": round(data.kurtosis(), 2),
            "min": round(data.min(), 2),
            "max": round(data.max(), 2),
            "range": round(data.max() - data.min(), 2),
            "normality_p_value": round(p_value, 4),
            "is_normal": p_value > 0.05
        }
    
    # ==================== UTILITY METHODS ====================
    def get_sample(self, n: int = 5) -> pd.DataFrame:
        """Get sample of data"""
        return self.df.head(n)
    
    def get_tail(self, n: int = 5) -> pd.DataFrame:
        """Get last n rows"""
        return self.df.tail(n)
    
    def filter_data(self, column: str, condition: str, value: Any) -> pd.DataFrame:
        """Filter data based on condition"""
        df = self.df.copy()
        
        if condition == '==':
            return df[df[column] == value]
        elif condition == '!=':
            return df[df[column] != value]
        elif condition == '>':
            return df[df[column] > value]
        elif condition == '>=':
            return df[df[column] >= value]
        elif condition == '<':
            return df[df[column] < value]
        elif condition == '<=':
            return df[df[column] <= value]
        elif condition == 'contains':
            return df[df[column].astype(str).str.contains(str(value), case=False, na=False)]
        
        return df
    
    def get_top_correlations(self, n: int = 10) -> pd.DataFrame:
        """Get top N correlations (excluding self-correlations)"""
        if len(self.numeric_cols) < 2:
            return pd.DataFrame()
        
        corr_matrix = self.get_correlation_matrix()
        
        # Get upper triangle of correlation matrix
        correlations = []
        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:  # Upper triangle only
                    correlations.append({
                        'Variable 1': col1,
                        'Variable 2': col2,
                        'Correlation': corr_matrix.iloc[i, j]
                    })
        
        corr_df = pd.DataFrame(correlations)
        corr_df['Abs Correlation'] = corr_df['Correlation'].abs()
        corr_df = corr_df.sort_values('Abs Correlation', ascending=False).head(n)
        corr_df = corr_df.drop('Abs Correlation', axis=1).reset_index(drop=True)
        
        return corr_df
    
    # ==================== TEXT PARSING ====================
    def extract_categories_from_text(self, column: str, delimiter: str = ',') -> pd.DataFrame:
        """
        Extract categories from complex text like:
        '#1 in Audible Audiobooks,#1 in Personal Success' -> ['Audible Audiobooks', 'Personal Success']
        """
        import re
        
        if column not in self.df.columns:
            return pd.DataFrame()
        
        all_categories = []
        
        for value in self.df[column].dropna():
            # Split by delimiter
            parts = str(value).split(delimiter)
            
            for part in parts:
                part = part.strip()
                # Remove ranking patterns like "#1 in ", "#2 in "
                cleaned = re.sub(r'^#?\d+\s*(in|IN|In)\s*', '', part)
                # Remove parenthetical notes like "(See Top 100...)"
                cleaned = re.sub(r'\([^)]*\)', '', cleaned)
                cleaned = cleaned.strip()
                
                if cleaned and len(cleaned) > 2:
                    all_categories.append(cleaned)
        
        # Count categories
        from collections import Counter
        category_counts = Counter(all_categories)
        
        result_df = pd.DataFrame(category_counts.most_common(20), columns=['Category', 'Count'])
        return result_df
    
    def get_text_column_stats(self, column: str) -> Dict[str, Any]:
        """Get statistics for a text column"""
        if column not in self.df.columns:
            return {"error": f"Column '{column}' not found"}
        
        data = self.df[column].dropna().astype(str)
        
        return {
            "column": column,
            "total_values": len(data),
            "unique_values": data.nunique(),
            "avg_length": round(data.str.len().mean(), 1),
            "max_length": data.str.len().max(),
            "min_length": data.str.len().min(),
            "contains_numbers": data.str.contains(r'\d', regex=True).sum(),
            "contains_special": data.str.contains(r'[#@$%&]', regex=True).sum(),
            "sample_values": data.head(3).tolist()
        }
