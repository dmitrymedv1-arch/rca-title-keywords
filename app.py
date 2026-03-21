import os
import sys
import warnings

# Отключаем предупреждения Streamlit о версиях
os.environ['STREAMLIT_WATCHER_TYPE'] = 'none'
os.environ['MPLBACKEND'] = 'Agg'

# Monkey patch для altair - создаем недостающий модуль
import types
try:
    import altair
    # Создаем недостающий модуль vegalite.v4
    if not hasattr(altair, 'vegalite'):
        altair.vegalite = types.ModuleType('altair.vegalite')
    if not hasattr(altair.vegalite, 'v4'):
        altair.vegalite.v4 = types.ModuleType('altair.vegalite.v4')
        altair.vegalite.v4.api = types.ModuleType('altair.vegalite.v4.api')
        # Создаем заглушку для Chart
        class ChartStub:
            def __init__(self, *args, **kwargs):
                pass
        altair.vegalite.v4.api.Chart = ChartStub
except ImportError:
    pass

# Теперь импортируем streamlit
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import io
import zipfile
import base64

# Импортируем adjust_text с обработкой ошибок
try:
    from adjustText import adjust_text
except ImportError:
    def adjust_text(texts, **kwargs):
        pass

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="📊 Title Keywords Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# SCIENTIFIC PLOTTING STYLE
# ============================================================================

def apply_scientific_style():
    """Apply scientific publication style to plots"""
    plt.style.use('default')
    plt.rcParams.update({
        # Font settings
        'font.size': 10,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        
        # Axes
        'axes.labelsize': 11,
        'axes.labelweight': 'bold',
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.facecolor': 'white',
        'axes.edgecolor': 'black',
        'axes.linewidth': 1.0,
        'axes.grid': False,
        
        # Ticks
        'xtick.color': 'black',
        'ytick.color': 'black',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4,
        'xtick.minor.size': 2,
        'ytick.major.size': 4,
        'ytick.minor.size': 2,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        
        # Legend
        'legend.fontsize': 10,
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': 'black',
        'legend.fancybox': False,
        
        # Figure
        'figure.dpi': 600,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'figure.facecolor': 'white',
        
        # Lines
        'lines.linewidth': 1.5,
        'lines.markersize': 6,
        'errorbar.capsize': 3,
    })

apply_scientific_style()

# ============================================================================
# DATA PARSING AND VALIDATION
# ============================================================================

def parse_title_keywords_data(input_text=None, uploaded_file=None):
    """
    Parse title keywords data from text or uploaded file
    Expected columns: Title term, Variants, Type, Analyzed count, Reference count,
                     Citing Count, Analyzed norm count, Reference norm count,
                     Citing norm Count, Total norm count
    """
    try:
        df = None
        
        if uploaded_file is not None:
            # Read from uploaded file
            try:
                for delimiter in ['\t', ',', ';']:
                    try:
                        uploaded_file.seek(0)
                        temp_df = pd.read_csv(uploaded_file, delimiter=delimiter)
                        if len(temp_df.columns) >= 3:
                            df = temp_df
                            st.success(f"✅ Parsed with delimiter: '{delimiter}'")
                            break
                    except:
                        continue
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
                return None
        
        elif input_text and input_text.strip():
            # Read from text field
            for delimiter in ['\t', ',', ';']:
                try:
                    temp_df = pd.read_csv(io.StringIO(input_text), delimiter=delimiter)
                    if len(temp_df.columns) >= 3:
                        df = temp_df
                        st.success(f"✅ Parsed with delimiter: '{delimiter}'")
                        break
                except:
                    continue
        
        if df is None or len(df) == 0:
            st.error("❌ No data could be parsed")
            return None
        
        # Standardize column names
        column_mapping = {
            'Title term': 'Term',
            'Term': 'Term',
            'Variants': 'Variants',
            'Type': 'Type',
            'Analyzed count': 'Analyzed_count',
            'Analyzed_count': 'Analyzed_count',
            'Reference count': 'Reference_count',
            'Reference_count': 'Reference_count',
            'Citing Count': 'Citing_count',
            'Citing_count': 'Citing_count',
            'Analyzed norm count': 'Analyzed_norm',
            'Analyzed_norm': 'Analyzed_norm',
            'Reference norm count': 'Reference_norm',
            'Reference_norm': 'Reference_norm',
            'Citing norm Count': 'Citing_norm',
            'Citing_norm': 'Citing_norm',
            'Total norm count': 'Total_norm',
            'Total_norm': 'Total_norm'
        }
        
        # Clean column names
        df.columns = [str(col).strip() for col in df.columns]
        
        # Apply mapping
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                df.rename(columns={old_col: new_col}, inplace=True)
        
        # Ensure numeric columns have correct type
        numeric_cols = ['Analyzed_count', 'Reference_count', 'Citing_count',
                       'Analyzed_norm', 'Reference_norm', 'Citing_norm', 'Total_norm']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # Remove rows with missing essential data
        df = df.dropna(subset=['Term', 'Total_norm'])
        
        if len(df) == 0:
            st.error("❌ No valid data after cleaning")
            return None
        
        # Calculate variants count
        if 'Variants' in df.columns:
            df['Variants_count'] = df['Variants'].apply(
                lambda x: len(str(x).split(',')) if pd.notna(x) else 1
            )
        
        # Calculate additional metrics
        df['Citing_Reference_Ratio'] = np.where(
            df['Reference_norm'] > 0,
            df['Citing_norm'] / df['Reference_norm'],
            0
        )
        
        # Calculate contribution percentage
        total_sum = df['Total_norm'].sum()
        if total_sum > 0:
            df['Contribution_pct'] = (df['Total_norm'] / total_sum) * 100
        
        # Reset index
        df = df.reset_index(drop=True)
        
        # Limit data size
        if len(df) > 5000:
            df = df.nlargest(5000, 'Total_norm')
            st.warning(f"⚠️ Data limited to 5000 rows (top 5000 by Total_norm)")
        
        st.success(f"✅ Successfully parsed {len(df)} rows with {len(df.columns)} columns")
        return df
    
    except Exception as e:
        st.error(f"❌ Error parsing data: {str(e)}")
        return None


def create_insights_report(df, top_n=20):
    """Create text report with insights for title keywords"""
    report = []
    report.append("=" * 70)
    report.append("📊 TITLE KEYWORDS ANALYSIS REPORT")
    report.append("=" * 70)
    
    # General statistics
    report.append(f"\n📈 GENERAL STATISTICS:")
    report.append(f"   • Total unique terms: {len(df):,}")
    
    if 'Type' in df.columns:
        type_counts = df['Type'].value_counts()
        report.append(f"   • Term types distribution:")
        for type_name, count in type_counts.head(5).items():
            report.append(f"     - {type_name}: {count} terms ({count/len(df)*100:.1f}%)")
    
    if 'Variants' in df.columns:
        avg_variants = df['Variants_count'].mean()
        max_variants = df['Variants_count'].max()
        report.append(f"   • Average variants per term: {avg_variants:.1f}")
        report.append(f"   • Maximum variants: {max_variants}")
    
    # Total norm statistics
    if 'Total_norm' in df.columns:
        report.append(f"\n📊 TOTAL NORM STATISTICS:")
        report.append(f"   • Mean: {df['Total_norm'].mean():.4f}")
        report.append(f"   • Median: {df['Total_norm'].median():.4f}")
        report.append(f"   • Std: {df['Total_norm'].std():.4f}")
        report.append(f"   • Range: {df['Total_norm'].min():.4f} - {df['Total_norm'].max():.4f}")
    
    # Top terms by different metrics
    report.append(f"\n🏆 TOP-{min(top_n, len(df))} TERMS BY KEY METRICS:")
    
    # By Total_norm
    if 'Total_norm' in df.columns and len(df) > 0:
        top_total = df.nlargest(min(top_n, len(df)), 'Total_norm')
        report.append(f"\n   1. By Total_norm (overall significance):")
        for idx, row in top_total.head(10).iterrows():
            term = row['Term'][:50] if len(str(row['Term'])) > 50 else row['Term']
            type_info = f" ({row['Type']})" if 'Type' in row and pd.notna(row['Type']) else ""
            report.append(f"      {term}{type_info}: {row['Total_norm']:.4f}")
    
    # By Citing_norm
    if 'Citing_norm' in df.columns and len(df) > 0:
        top_citing = df.nlargest(min(top_n, len(df)), 'Citing_norm')
        report.append(f"\n   2. By Citing_norm (recent relevance):")
        for idx, row in top_citing.head(10).iterrows():
            term = row['Term'][:50] if len(str(row['Term'])) > 50 else row['Term']
            type_info = f" ({row['Type']})" if 'Type' in row and pd.notna(row['Type']) else ""
            report.append(f"      {term}{type_info}: {row['Citing_norm']:.4f}")
    
    # By Citing_Reference_Ratio
    if 'Citing_Reference_Ratio' in df.columns and len(df) > 0:
        top_ratio = df.nlargest(min(top_n, len(df)), 'Citing_Reference_Ratio')
        report.append(f"\n   3. By Citing/Reference Ratio (emerging trends):")
        for idx, row in top_ratio.head(10).iterrows():
            term = row['Term'][:50] if len(str(row['Term'])) > 50 else row['Term']
            type_info = f" ({row['Type']})" if 'Type' in row and pd.notna(row['Type']) else ""
            report.append(f"      {term}{type_info}: {row['Citing_Reference_Ratio']:.3f}")
    
    # Statistics by type
    if 'Type' in df.columns:
        report.append(f"\n📊 STATISTICS BY TERM TYPE:")
        type_stats = df.groupby('Type').agg({
            'Total_norm': ['count', 'mean', 'sum'],
            'Citing_norm': 'mean',
            'Reference_norm': 'mean'
        }).round(4)
        
        for type_name in type_stats.index:
            if isinstance(type_name, str) and len(type_name) > 0:
                count = int(type_stats.loc[type_name, ('Total_norm', 'count')])
                mean_total = type_stats.loc[type_name, ('Total_norm', 'mean')]
                sum_total = type_stats.loc[type_name, ('Total_norm', 'sum')]
                report.append(f"   • {type_name}: {count} terms, avg Total_norm: {mean_total:.4f}, sum: {sum_total:.4f}")
    
    # Correlations
    report.append(f"\n🔗 KEY CORRELATIONS:")
    numeric_cols = ['Analyzed_norm', 'Reference_norm', 'Citing_norm', 'Total_norm']
    available_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(available_cols) > 1:
        corr_matrix = df[available_cols].corr()
        strong_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.5:
                    strong_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
        
        if strong_corr:
            for col1, col2, corr in strong_corr[:5]:
                report.append(f"   • {col1} ↔ {col2}: {corr:.3f}")
        else:
            report.append("   • No strong correlations (>0.5) found")
    
    return "\n".join(report)


def add_labels_with_strategy(ax, x_coords, y_coords, labels, strategy='smart', sizes=None):
    """Add labels to plot with different strategies to avoid overlap"""
    if len(x_coords) == 0 or len(y_coords) == 0 or len(labels) == 0:
        return ax
    
    x_coords = np.array(x_coords)
    y_coords = np.array(y_coords)
    labels = np.array(labels)
    
    if strategy == 'all':
        for i in range(min(len(x_coords), len(y_coords), len(labels))):
            try:
                ax.annotate(str(labels[i]), xy=(x_coords[i], y_coords[i]), 
                           xytext=(5, 5), textcoords='offset points', 
                           fontsize=8, alpha=0.8)
            except:
                continue
    
    elif strategy == 'top':
        if sizes is not None and len(sizes) == len(labels):
            n_labels = max(5, min(len(labels), len(labels) // 4))
            try:
                sizes_array = np.array(sizes)
                indices = np.argsort(sizes_array)[-n_labels:]
                for idx in indices:
                    if 0 <= idx < len(labels):
                        try:
                            ax.annotate(str(labels[idx]), xy=(x_coords[idx], y_coords[idx]), 
                                       xytext=(5, 5), textcoords='offset points', 
                                       fontsize=8, alpha=0.8, fontweight='bold')
                        except:
                            continue
            except:
                n_labels = min(10, len(labels))
                for i in range(n_labels):
                    try:
                        ax.annotate(str(labels[i]), xy=(x_coords[i], y_coords[i]), 
                                   xytext=(5, 5), textcoords='offset points', 
                                   fontsize=8, alpha=0.8)
                    except:
                        continue
    
    elif strategy == 'manual':
        directions = [(10, 10), (10, -10), (-10, 10), (-10, -10), (15, 0), (-15, 0), (0, 15), (0, -15)]
        used_positions = []
        
        for i in range(min(len(x_coords), len(y_coords), len(labels))):
            x, y = x_coords[i], y_coords[i]
            label = str(labels[i])
            
            for dx, dy in directions:
                text_pos = (x + dx, y + dy)
                too_close = False
                for used_pos in used_positions:
                    dist = np.sqrt((text_pos[0] - used_pos[0])**2 + (text_pos[1] - used_pos[1])**2)
                    if dist < 20:
                        too_close = True
                        break
                
                if not too_close:
                    try:
                        ax.annotate(label, xy=(x, y), xytext=(dx, dy),
                                   textcoords='offset points', fontsize=8, alpha=0.8,
                                   arrowprops=dict(arrowstyle='-', color='gray', alpha=0.3, lw=0.5))
                        used_positions.append(text_pos)
                        break
                    except:
                        continue
    
    elif strategy == 'smart':
        try:
            texts = []
            for i in range(min(len(x_coords), len(y_coords), len(labels))):
                try:
                    texts.append(ax.text(x_coords[i], y_coords[i], str(labels[i]), 
                                        fontsize=8, alpha=0.8))
                except:
                    continue
            if texts:
                adjust_text(texts, arrowprops=dict(arrowstyle='-', color='gray', alpha=0.3, lw=0.5))
        except:
            add_labels_with_strategy(ax, x_coords, y_coords, labels, 'manual', sizes)
    
    return ax


def wrap_text(text, max_chars=20):
    """Wrap text for better display"""
    if not isinstance(text, str):
        return str(text)
    if len(text) <= max_chars:
        return text
    words = text.split()
    wrapped = ''
    current_line = ''
    for word in words:
        if len(current_line + ' ' + word) <= max_chars:
            current_line += ' ' + word if current_line else word
        else:
            wrapped += current_line + '\n'
            current_line = word
    wrapped += current_line
    return wrapped


# ============================================================================
# PLOT GENERATION FUNCTIONS
# ============================================================================

def create_bubble_plot(df, top_n=20, label_strategy='smart', settings=None):
    """1. Bubble Plot: Significance vs Recent Activity"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Bubble Plot (No Data)')
        return fig
    
    # Get columns
    x_col = 'Total_norm'
    y_col = 'Citing_norm'
    
    if x_col not in top_df.columns or y_col not in top_df.columns:
        ax.text(0.5, 0.5, f'Required columns not found: {x_col}, {y_col}', 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Color by type
    colors = []
    if 'Type' in top_df.columns:
        type_categories = top_df['Type'].fillna('Unknown')
        unique_types = type_categories.unique()
        cmap = plt.cm.get_cmap(settings.get('cmap', 'viridis'))
        color_dict = {t: cmap(i / max(1, len(unique_types)-1)) for i, t in enumerate(unique_types)}
        colors = [color_dict[t] for t in type_categories]
    else:
        colors = [settings.get('scatter_color', '#0000FF')] * len(top_df)
    
    # Size by total norm
    sizes = top_df['Total_norm'] * 800 + 100
    
    # Create scatter plot
    scatter = ax.scatter(top_df[x_col], top_df[y_col], s=sizes, c=colors, 
                         alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # Add labels
    add_labels_with_strategy(ax, top_df[x_col], top_df[y_col], 
                            top_df['Term'].values, label_strategy, sizes)
    
    # Add quadrant lines
    x_median = top_df[x_col].median()
    y_median = top_df[y_col].median()
    ax.axhline(y=y_median, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvline(x=x_median, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add quadrant labels
    ax.text(0.05, 0.95, 'High Significance\nHigh Relevance', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top',
            bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.8))
    ax.text(0.05, 0.05, 'Low Significance\nHigh Relevance', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='bottom',
            bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.8))
    ax.text(0.95, 0.95, 'High Significance\nLow Relevance', transform=ax.transAxes,
            fontsize=9, fontweight='bold', ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.8))
    ax.text(0.95, 0.05, 'Low Significance\nLow Relevance', transform=ax.transAxes,
            fontsize=9, fontweight='bold', ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='#E8F4FD', alpha=0.8))
    
    ax.set_xlabel('Total Norm (Overall Significance)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Citing Norm (Recent Relevance)', fontsize=11, fontweight='bold')
    ax.set_title(f'Bubble Plot: Significance vs Recent Relevance (Top-{len(top_df)} Terms)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add legend for types
    if 'Type' in top_df.columns and len(unique_types) <= 10:
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=color_dict[t], edgecolor='black', label=t) 
                          for t in unique_types]
        ax.legend(handles=legend_elements, title='Term Type', fontsize=9, 
                 title_fontsize=10, loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig


def create_grouped_bar_chart(df, top_n=15, settings=None):
    """2. Grouped Bar Chart: Source Distribution Profile"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Grouped Bar Chart (No Data)')
        return fig
    
    # Get source columns
    source_cols = ['Analyzed_norm', 'Reference_norm', 'Citing_norm']
    available_cols = [col for col in source_cols if col in top_df.columns]
    
    if len(available_cols) < 2:
        ax.text(0.5, 0.5, 'Insufficient source columns for grouped bar chart', 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Prepare plot data
    plot_data = top_df[['Term'] + available_cols].copy()
    plot_data = plot_data.set_index('Term')
    
    # Ensure numeric
    for col in available_cols:
        plot_data[col] = pd.to_numeric(plot_data[col], errors='coerce').fillna(0)
    
    x = np.arange(len(plot_data))
    width = 0.8 / len(available_cols)
    
    # Colors for bars
    colors_bar = ['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6', '#F39C12']
    
    for i, col in enumerate(available_cols):
        offset = width * (i - len(available_cols)/2 + 0.5)
        values = plot_data[col].values
        bars = ax.bar(x + offset, values, width, 
                     label=col.replace('_norm', ''), 
                     alpha=0.8, color=colors_bar[i % len(colors_bar)], 
                     edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Title Terms', fontsize=11, fontweight='bold')
    ax.set_ylabel('Normalized Value', fontsize=11, fontweight='bold')
    ax.set_title(f'Source Distribution Profile (Top-{len(plot_data)} Terms)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.set_xticks(x)
    
    # Wrap labels
    x_labels = [wrap_text(str(t), 25) for t in plot_data.index]
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
    
    ax.legend(title='Source Type', fontsize=9, title_fontsize=10, 
              loc='upper left', bbox_to_anchor=(1.02, 1))
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig


def create_heatmap(df, settings=None):
    """3. Heatmap: Term Type vs Metric Profile"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    if 'Type' not in df.columns:
        ax.text(0.5, 0.5, 'No "Type" column found for heatmap', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Heatmap (Type Data Missing)')
        return fig
    
    # Prepare metrics
    metrics = ['Analyzed_norm', 'Reference_norm', 'Citing_norm']
    available_metrics = [m for m in metrics if m in df.columns]
    
    if len(available_metrics) < 2:
        ax.text(0.5, 0.5, 'Insufficient metrics for heatmap', 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Filter valid types
    df_valid = df[df['Type'].notna()].copy()
    if len(df_valid) == 0:
        ax.text(0.5, 0.5, 'No valid Type values', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Group by type
    type_metrics = df_valid.groupby('Type')[available_metrics].mean().round(4)
    
    if len(type_metrics) == 0:
        ax.text(0.5, 0.5, 'No data after grouping', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Normalize for heatmap
    heatmap_data = (type_metrics - type_metrics.min()) / (type_metrics.max() - type_metrics.min() + 1e-10)
    
    # Create heatmap
    cmap = plt.cm.get_cmap(settings.get('cmap', 'YlOrRd'))
    im = ax.imshow(heatmap_data, aspect='auto', cmap=cmap)
    
    # Set labels
    ax.set_xticks(np.arange(len(heatmap_data.columns)))
    ax.set_yticks(np.arange(len(heatmap_data.index)))
    
    metric_labels = [m.replace('_norm', '').replace('_', ' ').title() for m in heatmap_data.columns]
    ax.set_xticklabels(metric_labels, rotation=45, ha='right', fontsize=10, fontweight='bold')
    
    y_labels = [wrap_text(str(t), 25) for t in heatmap_data.index]
    ax.set_yticklabels(y_labels, fontsize=10, fontweight='bold')
    
    # Add values in cells
    for i in range(len(heatmap_data.index)):
        for j in range(len(heatmap_data.columns)):
            value = type_metrics.iloc[i, j]
            if not np.isnan(value):
                text_color = 'white' if heatmap_data.iloc[i, j] > 0.6 else 'black'
                ax.text(j, i, f'{value:.3f}', ha='center', va='center', 
                        color=text_color, fontsize=9, fontweight='bold')
    
    ax.set_title('Heatmap: Average Metric Values by Term Type', 
                 fontsize=12, fontweight='bold', pad=20)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label('Normalized Value', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    return fig


def create_scatter_citation(df, top_n=30, label_strategy='smart', settings=None):
    """4. Scatter Plot: Reference vs Citing Dynamics"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Citation Dynamics (No Data)')
        return fig
    
    x_col = 'Reference_norm'
    y_col = 'Citing_norm'
    
    if x_col not in top_df.columns or y_col not in top_df.columns:
        ax.text(0.5, 0.5, f'Required columns not found: {x_col}, {y_col}', 
                ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Size by analyzed norm or total norm
    if 'Analyzed_norm' in top_df.columns:
        sizes = top_df['Analyzed_norm'] * 600 + 80
    else:
        sizes = top_df['Total_norm'] * 600 + 80
    
    # Color by citing/reference ratio
    colors = []
    if 'Citing_Reference_Ratio' in top_df.columns:
        for ratio in top_df['Citing_Reference_Ratio']:
            if ratio > 1.5:
                colors.append('#E74C3C')  # Red - high citing
            elif ratio > 0.5:
                colors.append('#F39C12')  # Orange - medium
            else:
                colors.append('#3498DB')  # Blue - low
    else:
        colors = ['#3498DB'] * len(top_df)
    
    # Create scatter plot
    scatter = ax.scatter(top_df[x_col], top_df[y_col], s=sizes, c=colors, 
                         alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # Add quadrant lines
    x_median = top_df[x_col].median()
    y_median = top_df[y_col].median()
    ax.axhline(y=y_median, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax.axvline(x=x_median, color='black', linestyle='--', alpha=0.5, linewidth=1)
    
    # Quadrant labels
    ax.text(0.05, 0.95, 'Emerging Trends\n(High Citing, Low Ref)', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top',
            bbox=dict(boxstyle='round', facecolor='#FFEAA7', alpha=0.8))
    ax.text(0.65, 0.95, 'Key Topics\n(High Citing, High Ref)', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top',
            bbox=dict(boxstyle='round', facecolor='#A3E4D7', alpha=0.8))
    ax.text(0.05, 0.05, 'Niche Areas\n(Low Citing, Low Ref)', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='bottom',
            bbox=dict(boxstyle='round', facecolor='#D5DBDB', alpha=0.8))
    ax.text(0.65, 0.05, 'Classical Topics\n(Low Citing, High Ref)', transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='bottom',
            bbox=dict(boxstyle='round', facecolor='#FAD7A0', alpha=0.8))
    
    # Add labels
    add_labels_with_strategy(ax, top_df[x_col], top_df[y_col], 
                            top_df['Term'].values, label_strategy, sizes)
    
    ax.set_xlabel('Reference Norm (Foundation / Background)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Citing Norm (Development / Recent Interest)', fontsize=11, fontweight='bold')
    ax.set_title(f'Citation Dynamics: Foundation vs Development (Top-{len(top_df)} Terms)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add legend for colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#E74C3C', edgecolor='black', label='High Citing/Ref (>1.5)'),
        Patch(facecolor='#F39C12', edgecolor='black', label='Medium (0.5-1.5)'),
        Patch(facecolor='#3498DB', edgecolor='black', label='Low (<0.5)')
    ]
    ax.legend(handles=legend_elements, title='Citing/Reference Ratio', 
              fontsize=9, title_fontsize=10, loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig


def create_variants_radial(df, top_n=12, settings=None):
    """5. Radial/Bar Chart: Term Variants Distribution"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    if 'Variants' not in df.columns or 'Variants_count' not in df.columns:
        ax.text(0.5, 0.5, 'Variants data not available', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Term Variants Distribution (No Data)')
        return fig
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Use horizontal bar chart for better readability
    terms = [wrap_text(str(t), 20) for t in top_df['Term']]
    variants_counts = top_df['Variants_count'].values
    colors_bar = plt.cm.viridis(np.linspace(0.2, 0.8, len(terms)))
    
    y_pos = np.arange(len(terms))
    bars = ax.barh(y_pos, variants_counts, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Add value labels
    for i, (bar, count) in enumerate(zip(bars, variants_counts)):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{int(count)}', va='center', fontsize=9, fontweight='bold')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(terms, fontsize=10)
    ax.set_xlabel('Number of Variants', fontsize=11, fontweight='bold')
    ax.set_title(f'Term Variants Distribution (Top-{len(terms)} Terms by Total Norm)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    return fig


def create_correlation_matrix(df, settings=None):
    """6. Correlation Matrix of Metrics"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Select numeric columns
    numeric_cols = ['Analyzed_norm', 'Reference_norm', 'Citing_norm', 'Total_norm']
    if 'Variants_count' in df.columns:
        numeric_cols.append('Variants_count')
    if 'Citing_Reference_Ratio' in df.columns:
        numeric_cols.append('Citing_Reference_Ratio')
    
    available_cols = [col for col in numeric_cols if col in df.columns]
    
    if len(available_cols) < 2:
        ax.text(0.5, 0.5, 'Need at least 2 numeric columns for correlation matrix', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Correlation Matrix (Insufficient Data)')
        return fig
    
    # Calculate correlation
    numeric_data = df[available_cols].copy()
    numeric_data = numeric_data.dropna()
    
    if len(numeric_data) < 2:
        ax.text(0.5, 0.5, 'Insufficient data points', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    corr_matrix = numeric_data.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Create heatmap
    cmap = plt.cm.get_cmap(settings.get('cmap', 'RdBu_r'))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap=cmap, center=0, ax=ax, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 10, "weight": "bold"})
    
    # Format labels
    label_map = {
        'Analyzed_norm': 'Analyzed Norm',
        'Reference_norm': 'Reference Norm',
        'Citing_norm': 'Citing Norm',
        'Total_norm': 'Total Norm',
        'Variants_count': 'Variants Count',
        'Citing_Reference_Ratio': 'Citing/Ref Ratio'
    }
    
    labels = [label_map.get(col, col.replace('_', ' ').title()) for col in corr_matrix.columns]
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10, fontweight='bold')
    ax.set_yticklabels(labels, rotation=0, fontsize=10, fontweight='bold')
    
    ax.set_title('Correlation Matrix of Title Keyword Metrics', 
                 fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def create_stacked_percentage(df, top_n=15, settings=None):
    """7. Stacked Percentage Bar: Normalized Source Contribution"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Get source columns
    source_cols = ['Analyzed_norm', 'Reference_norm', 'Citing_norm']
    available_cols = [col for col in source_cols if col in df.columns]
    
    if len(available_cols) < 2:
        ax.text(0.5, 0.5, 'Insufficient source columns for stacked chart', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Stacked Percentage Bar (Insufficient Data)')
        return fig
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Calculate percentages
    source_data = top_df[available_cols].copy()
    source_data = source_data.fillna(0)
    row_sums = source_data.sum(axis=1)
    source_data = source_data.div(row_sums + 1e-10, axis=0) * 100
    
    x = np.arange(len(source_data))
    bottom = np.zeros(len(source_data))
    
    colors = ['#E74C3C', '#3498DB', '#2ECC71']
    for i, col in enumerate(available_cols):
        values = source_data[col].values
        bars = ax.bar(x, values, bottom=bottom, 
                     label=col.replace('_norm', ''), 
                     color=colors[i % len(colors)], 
                     alpha=0.8, edgecolor='black', linewidth=0.5)
        bottom += values
    
    ax.set_xlabel('Title Terms', fontsize=11, fontweight='bold')
    ax.set_ylabel('Percentage Distribution (%)', fontsize=11, fontweight='bold')
    ax.set_title(f'Normalized Source Distribution (Top-{len(source_data)} Terms)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.set_xticks(x)
    
    # Wrap labels
    x_labels = [wrap_text(str(t), 25) for t in top_df['Term']]
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
    
    ax.legend(title='Source Type', fontsize=9, title_fontsize=10, 
              loc='upper left', bbox_to_anchor=(1.02, 1))
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig


def create_word_cloud_bubble(df, top_n=50, settings=None):
    """8. Bubble Cloud for Term Types"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Prepare data
    top_df = df.nlargest(min(top_n, len(df)), 'Total_norm').copy()
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Term Bubble Cloud (No Data)')
        return fig
    
    # Generate positions
    np.random.seed(42)
    n_points = len(top_df)
    angles = np.random.uniform(0, 2 * np.pi, n_points)
    radii = np.random.power(1.5, n_points) * 0.8
    
    x = radii * np.cos(angles) * 5
    y = radii * np.sin(angles) * 4
    
    # Size by total norm
    sizes = top_df['Total_norm'].values * 800 + 100
    sizes = np.clip(sizes, 50, 2000)
    
    # Color by type
    if 'Type' in top_df.columns:
        type_categories = top_df['Type'].fillna('Unknown')
        unique_types = type_categories.unique()
        cmap = plt.cm.get_cmap(settings.get('cmap', 'Set2'))
        color_dict = {t: cmap(i / max(1, len(unique_types)-1)) for i, t in enumerate(unique_types)}
        colors = [color_dict[t] for t in type_categories]
    else:
        colors = [settings.get('scatter_color', '#3498DB')] * len(top_df)
    
    # Create scatter
    scatter = ax.scatter(x, y, s=sizes, c=colors, alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # Add labels
    for i, (xi, yi, term) in enumerate(zip(x, y, top_df['Term'])):
        term_str = str(term)
        if len(term_str) > 20:
            term_str = term_str[:17] + '...'
        ax.annotate(term_str, xy=(xi, yi), xytext=(3, 3), 
                   textcoords='offset points', fontsize=8, alpha=0.8)
    
    ax.set_xlim(-6, 6)
    ax.set_ylim(-5, 5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    ax.set_title(f'Term Bubble Cloud (Top-{len(top_df)} Terms by Total Norm)', 
                 fontsize=12, fontweight='bold', pad=20)
    
    # Add legend
    if 'Type' in top_df.columns and len(unique_types) <= 10:
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=color_dict[t], edgecolor='black', label=t) 
                          for t in unique_types]
        ax.legend(handles=legend_elements, title='Term Type', fontsize=9, 
                 title_fontsize=10, loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    return fig


def create_variants_complexity(df, top_n=15, settings=None):
    """9. Variants Complexity Chart"""
    if settings is None:
        settings = {}
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    if 'Variants' not in df.columns or 'Variants_count' not in df.columns:
        ax.text(0.5, 0.5, 'Variants data not available', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Variants Complexity (No Data)')
        return fig
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Create horizontal bar chart with color by type
    terms = [wrap_text(str(t), 20) for t in top_df['Term']]
    variants_counts = top_df['Variants_count'].values
    
    if 'Type' in top_df.columns:
        types = top_df['Type'].fillna('Unknown')
        unique_types = types.unique()
        cmap = plt.cm.get_cmap(settings.get('cmap', 'viridis'))
        color_dict = {t: cmap(i / max(1, len(unique_types)-1)) for i, t in enumerate(unique_types)}
        colors = [color_dict[t] for t in types]
    else:
        colors = [settings.get('scatter_color', '#3498DB')] * len(top_df)
    
    y_pos = np.arange(len(terms))
    bars = ax.barh(y_pos, variants_counts, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Add value labels
    for i, (bar, count) in enumerate(zip(bars, variants_counts)):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{int(count)}', va='center', fontsize=9, fontweight='bold')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(terms, fontsize=10)
    ax.set_xlabel('Number of Variants', fontsize=11, fontweight='bold')
    ax.set_title(f'Term Variants Complexity (Top-{len(terms)} Terms by Total Norm)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
    
    # Add legend
    if 'Type' in top_df.columns and len(unique_types) <= 10:
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=color_dict[t], edgecolor='black', label=t) 
                          for t in unique_types]
        ax.legend(handles=legend_elements, title='Term Type', fontsize=9, 
                 title_fontsize=10, loc='lower right')
    
    plt.tight_layout()
    return fig


def create_radar_chart(df, top_n=5, settings=None):
    """10. Radar Chart: Term Profile Comparison"""
    if settings is None:
        settings = {}
    
    metrics = ['Analyzed_norm', 'Reference_norm', 'Citing_norm']
    available_metrics = [m for m in metrics if m in df.columns]
    
    if len(available_metrics) < 3:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.text(0.5, 0.5, 'Insufficient metrics for radar chart (need all 3 source norms)', 
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Radar Chart (Insufficient Data)')
        return fig
    
    # Prepare data
    top_df = df.nlargest(top_n, 'Total_norm').copy().reset_index(drop=True)
    
    if len(top_df) == 0:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        return fig
    
    # Number of variables
    N = len(available_metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    
    # Colors for different terms
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_df)))
    
    for idx, (_, row) in enumerate(top_df.iterrows()):
        values = [row[col] for col in available_metrics]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=wrap_text(str(row['Term']), 15),
                color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    # Set labels
    metric_labels = [m.replace('_norm', '').replace('_', ' ').title() for m in available_metrics]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=10, fontweight='bold')
    
    ax.set_ylim(0, max(df[available_metrics].max().max(), 0.5))
    ax.set_title(f'Term Profile Comparison (Top-{len(top_df)} Terms)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)
    ax.grid(True)
    
    plt.tight_layout()
    return fig


def create_download_zip(plots_dict, df, report):
    """Create ZIP archive with all plots and data"""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Save plots
        for name, fig in plots_dict.items():
            img_buffer = io.BytesIO()
            fig.savefig(img_buffer, format='png', dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='black')
            img_buffer.seek(0)
            zip_file.writestr(f'plots/{name}.png', img_buffer.read())
        
        # Save processed data
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        zip_file.writestr('title_keywords_data.csv', csv_buffer.getvalue())
        
        # Save report
        zip_file.writestr('analysis_report.txt', report)
        
        # Save README
        readme = """TITLE KEYWORDS ANALYSIS - RESULTS
====================================

Archive Contents:
1. plots/ - directory with all plots
2. title_keywords_data.csv - processed data with calculated columns
3. analysis_report.txt - text report with insights

Plot Descriptions:
- 1_bubble_plot: Significance vs Recent Relevance
- 2_grouped_bar: Source Distribution Profile
- 3_heatmap: Term Type vs Metric Profile
- 4_scatter_citation: Foundation vs Development Dynamics
- 5_variants_radial: Term Variants Distribution
- 6_correlation_matrix: Correlation of Metrics
- 7_stacked_percentage: Normalized Source Contribution
- 8_bubble_cloud: Term Bubble Cloud by Type
- 9_variants_complexity: Variants Complexity Chart
- 10_radar_chart: Term Profile Comparison

All plots are in scientific style with white background and black borders.
"""
        zip_file.writestr('README.txt', readme)
    
    zip_buffer.seek(0)
    return zip_buffer


# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    """Main Streamlit application"""
    
    # Header
    st.title("📊 Title Keywords Analyzer")
    st.markdown("Interactive visualization tool for analyzing title keywords with scientific publication style")
    st.markdown("---")
    
    # Initialize session state
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'analyze' not in st.session_state:
        st.session_state.analyze = False
    if 'plot_settings' not in st.session_state:
        st.session_state.plot_settings = {}
    
    # Sidebar for input controls
    with st.sidebar:
        st.header("📝 Data Input")
        
        # Data loading method
        upload_method = st.radio(
            "Select data loading method:",
            ['Paste CSV/TSV data', 'Upload CSV file', 'Use example data'],
            index=0
        )
        
        if upload_method == 'Paste CSV/TSV data':
            data_text = st.text_area(
                "Paste data here (with headers)\nSeparator: tab or comma",
                height=200,
                help="Paste your title keywords data with headers"
            )
            
            if st.button("📊 Parse Data", type="primary", key="parse_data"):
                if data_text.strip():
                    with st.spinner("Parsing data..."):
                        df = parse_title_keywords_data(input_text=data_text)
                        if df is not None:
                            st.session_state.df = df
                            st.session_state.analyze = False
                            st.rerun()
                else:
                    st.error("Please paste data in the text field")
        
        elif upload_method == 'Upload CSV file':
            uploaded_file = st.file_uploader(
                "Select CSV/TSV file",
                type=['csv', 'tsv', 'txt'],
                help="Upload a CSV or TSV file with your title keywords data"
            )
            
            if st.button("📊 Parse Data", type="primary", key="parse_upload"):
                if uploaded_file is not None:
                    with st.spinner("Parsing data..."):
                        df = parse_title_keywords_data(uploaded_file=uploaded_file)
                        if df is not None:
                            st.session_state.df = df
                            st.session_state.analyze = False
                            st.rerun()
                else:
                    st.error("Please upload a file first")
        
        elif upload_method == 'Use example data':
            if st.button("📊 Load Example Data", type="primary", key="parse_example"):
                with st.spinner("Loading example data..."):
                    example_data = """Title term\tVariants\tType\tAnalyzed count\tReference count\tCiting Count\tAnalyzed norm count\tReference norm count\tCiting norm Count\tTotal norm count
high\thigh\tscientific\t14\t828\t207\t0.7\t0.3677\t0.5505\t1.6182
cell\tcell, cells\tcontent\t13\t734\t104\t0.65\t0.3259\t0.2766\t1.2525
oxide\toxidation, oxide\tcontent\t9\t813\t133\t0.45\t0.361\t0.3537\t1.1647
high-entropy\thigh-efficiency, high-entropy, high-performing, high-rate, high-throughput\tcompound\t12\t381\t124\t0.6\t0.1692\t0.3298\t1.099
solid\tsolid, solids\tcontent\t9\t584\t87\t0.45\t0.2593\t0.2314\t0.9407
fuel\tfuel, fuels\tcontent\t6\t614\t59\t0.3\t0.2726\t0.1569\t0.7296
materi\tmaterial, materials\tcontent\t9\t231\t58\t0.45\t0.1026\t0.1543\t0.7068
oxid\toxides\tcontent\t9\t174\t57\t0.45\t0.0773\t0.1516\t0.6789
energy\tenergetics, energies, energy\tscientific\t8\t132\t27\t0.4\t0.0586\t0.0718\t0.5304
ceramy\tceramic, ceramics, ceramization\tcontent\t4\t271\t40\t0.2\t0.1203\t0.1064\t0.4267
perovskite\tperovskite, perovskites, perovskties\tcontent\t2\t280\t71\t0.1\t0.1243\t0.1888\t0.4132
apply\tapplication, applications, applying\tscientific\t5\t140\t29\t0.25\t0.0622\t0.0771\t0.3893
entropy\tentropic, entropies, entropy\tcontent\t1\t264\t73\t0.05\t0.1172\t0.1941\t0.3614
review\treview, reviewing, reviews\tscientific\t4\t164\t32\t0.2\t0.0728\t0.0851\t0.3579
progress\tprogram, progress, progresses\tscientific\t5\t47\t14\t0.25\t0.0209\t0.0372\t0.3081
performance\tperformance, performances\tscientific\t1\t243\t50\t0.05\t0.1079\t0.133\t0.2909
air\tair\tcontent\t3\t108\t18\t0.15\t0.048\t0.0479\t0.2458
storage\tstorage\tcontent\t3\t90\t20\t0.15\t0.04\t0.0532\t0.2432
oxygen\toxygen\tcontent\t1\t189\t39\t0.05\t0.0839\t0.1037\t0.2376
synthesi\tsynthesis, synthesized, synthetic\tcontent\t2\t120\t29\t0.1\t0.0533\t0.0771\t0.2304
protony\tproton, protonic, prototypical\tcontent\t2\t146\t20\t0.1\t0.0648\t0.0532\t0.218"""
                    df = parse_title_keywords_data(input_text=example_data)
                    if df is not None:
                        st.session_state.df = df
                        st.session_state.analyze = False
                        st.rerun()
        
        st.markdown("---")
        
        # Analysis parameters - only show if data is loaded
        if st.session_state.df is not None:
            st.header("⚙️ Analysis Parameters")
            
            # Global parameters
            label_strategy = st.selectbox(
                "Label placement strategy:",
                ['smart', 'top', 'manual', 'all'],
                index=0,
                help="Choose how to place labels on plots to avoid overlap"
            )
            st.session_state.label_strategy = label_strategy
            
            # Number of terms for plots
            max_terms = min(100, len(st.session_state.df))
            top_n_default = min(20, max_terms)
            top_n = st.slider(
                "Number of terms to show in plots:",
                min_value=5,
                max_value=max_terms,
                value=top_n_default,
                step=5,
                help="Controls how many top terms are displayed in each plot"
            )
            st.session_state.top_n = top_n
            
            st.markdown("---")
            
            # Analysis button
            if st.button("🔍 Generate Visualizations", type="primary", use_container_width=True):
                st.session_state.analyze = True
                st.rerun()
    
    # Main content area
    if st.session_state.df is not None and st.session_state.analyze:
        df = st.session_state.df
        top_n = st.session_state.get('top_n', 20)
        label_strategy = st.session_state.get('label_strategy', 'smart')
        
        st.header("📊 Analysis Results")
        
        # Create report
        with st.spinner("Generating report..."):
            report = create_insights_report(df, top_n)
        
        # Display report in expandable section
        with st.expander("📋 Analysis Report", expanded=True):
            st.text(report)
        
        st.header("📈 Visualization Plots")
        
        # Define available plots
        plot_types = [
            ("1_bubble_plot", "Bubble Plot: Significance vs Recent Relevance"),
            ("2_grouped_bar", "Grouped Bar: Source Distribution Profile"),
            ("3_heatmap", "Heatmap: Term Type vs Metric Profile"),
            ("4_scatter_citation", "Scatter: Foundation vs Development Dynamics"),
            ("5_variants_radial", "Variants Distribution"),
            ("6_correlation_matrix", "Correlation Matrix"),
            ("7_stacked_percentage", "Stacked Bar: Source Contribution"),
            ("8_bubble_cloud", "Bubble Cloud: Term Types"),
            ("9_variants_complexity", "Variants Complexity Chart"),
            ("10_radar_chart", "Radar Chart: Term Profile Comparison")
        ]
        
        # Create tabs for each plot
        tabs = st.tabs([name for _, name in plot_types])
        
        all_plots = {}
        
        for tab, (plot_key, plot_name) in zip(tabs, plot_types):
            with tab:
                col1, col2 = st.columns([3, 1])
                
                with col2:
                    st.subheader(f"Settings")
                    
                    # Plot-specific settings container
                    with st.expander("📏 Font Sizes", expanded=False):
                        title_size = st.slider(
                            "Title font size",
                            min_value=8, max_value=20, value=12, step=1,
                            key=f"{plot_key}_title_size"
                        )
                        label_size = st.slider(
                            "Axis label font size",
                            min_value=8, max_value=16, value=11, step=1,
                            key=f"{plot_key}_label_size"
                        )
                    
                    with st.expander("🎨 Colors", expanded=False):
                        cmap_options = ['viridis', 'plasma', 'inferno', 'magma', 'cividis',
                                       'coolwarm', 'RdBu_r', 'Set2', 'Set3']
                        cmap = st.selectbox(
                            "Color map",
                            cmap_options, index=0,
                            key=f"{plot_key}_cmap"
                        )
                        scatter_color = st.color_picker(
                            "Scatter color",
                            value='#0000FF',
                            key=f"{plot_key}_color"
                        )
                    
                    with st.expander("⚙️ Other Settings", expanded=False):
                        grid_alpha = st.slider(
                            "Grid transparency",
                            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
                            key=f"{plot_key}_grid_alpha"
                        )
                        plot_top_n = st.slider(
                            "Number of terms for this plot",
                            min_value=5, max_value=min(100, len(df)), 
                            value=min(top_n, len(df)), step=5,
                            key=f"{plot_key}_top_n"
                        )
                    
                    # Regenerate button
                    if st.button(f"🔄 Update Plot", key=f"update_{plot_key}"):
                        st.rerun()
                
                with col1:
                    with st.spinner(f"Creating {plot_name}..."):
                        settings = {
                            'title_fontsize': title_size,
                            'label_fontsize': label_size,
                            'cmap': cmap,
                            'scatter_color': scatter_color,
                            'grid_alpha': grid_alpha
                        }
                        
                        # Generate the specific plot
                        if plot_key == "1_bubble_plot":
                            fig = create_bubble_plot(df, plot_top_n, label_strategy, settings)
                        elif plot_key == "2_grouped_bar":
                            fig = create_grouped_bar_chart(df, plot_top_n, settings)
                        elif plot_key == "3_heatmap":
                            fig = create_heatmap(df, settings)
                        elif plot_key == "4_scatter_citation":
                            fig = create_scatter_citation(df, plot_top_n, label_strategy, settings)
                        elif plot_key == "5_variants_radial":
                            fig = create_variants_radial(df, plot_top_n, settings)
                        elif plot_key == "6_correlation_matrix":
                            fig = create_correlation_matrix(df, settings)
                        elif plot_key == "7_stacked_percentage":
                            fig = create_stacked_percentage(df, plot_top_n, settings)
                        elif plot_key == "8_bubble_cloud":
                            fig = create_word_cloud_bubble(df, plot_top_n, settings)
                        elif plot_key == "9_variants_complexity":
                            fig = create_variants_complexity(df, plot_top_n, settings)
                        elif plot_key == "10_radar_chart":
                            fig = create_radar_chart(df, min(5, plot_top_n), settings)
                        else:
                            fig = None
                        
                        if fig is not None:
                            all_plots[plot_key] = fig
                            st.pyplot(fig)
                            plt.close(fig)
        
        # Download section
        if all_plots:
            st.header("💾 Download Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📥 Download All Plots (ZIP)", type="secondary"):
                    with st.spinner("Creating ZIP archive..."):
                        zip_buffer = create_download_zip(all_plots, df, report)
                        b64 = base64.b64encode(zip_buffer.getvalue()).decode()
                        filename = f"title_keywords_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.zip"
                        
                        href = f'<a href="data:application/zip;base64,{b64}" download="{filename}">⬇️ Download ZIP Archive</a>'
                        st.markdown(href, unsafe_allow_html=True)
            
            with col2:
                csv = df.to_csv(index=False)
                b64_csv = base64.b64encode(csv.encode()).decode()
                href_csv = f'<a href="data:file/csv;base64,{b64_csv}" download="title_keywords_data.csv">📄 Download Processed Data (CSV)</a>'
                st.markdown(href_csv, unsafe_allow_html=True)
    
    else:
        # Welcome screen
        st.header("Welcome to Title Keywords Analyzer")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **📊 Data Analysis**
            - Parse CSV/TSV data
            - Automatic column detection
            - Calculate derived metrics
            """)
        
        with col2:
            st.info("""
            **📈 Visualization**
            - 10 different plot types
            - Scientific styling
            - Interactive customization
            """)
        
        with col3:
            st.info("""
            **⚙️ Customization**
            - Per-plot settings
            - Label placement strategies
            - Download all results
            """)
        
        st.markdown("---")
        
        st.subheader("📋 Required Data Format")
        st.markdown("""
        Your data should include the following columns:
        - **Title term**: The keyword/term
        - **Variants**: Alternative forms (comma-separated)
        - **Type**: Term category (scientific, content, compound)
        - **Analyzed count/norm**: Frequency in analyzed articles
        - **Reference count/norm**: Frequency in reference articles
        - **Citing Count/norm**: Frequency in citing articles
        - **Total norm count**: Combined normalized score
        """)
        
        # Show example
        with st.expander("📋 View Example Data Format"):
            example_df = pd.DataFrame({
                'Title term': ['high', 'cell', 'oxide', 'high-entropy'],
                'Variants': ['high', 'cell, cells', 'oxidation, oxide', 'high-efficiency, high-entropy'],
                'Type': ['scientific', 'content', 'content', 'compound'],
                'Analyzed count': [14, 13, 9, 12],
                'Reference count': [828, 734, 813, 381],
                'Citing Count': [207, 104, 133, 124],
                'Analyzed norm count': [0.7, 0.65, 0.45, 0.6],
                'Reference norm count': [0.3677, 0.3259, 0.361, 0.1692],
                'Citing norm Count': [0.5505, 0.2766, 0.3537, 0.3298],
                'Total norm count': [1.6182, 1.2525, 1.1647, 1.099]
            })
            st.dataframe(example_df, use_container_width=True)
        
        st.markdown("---")
        st.caption("Load your data using the sidebar controls to start the analysis.")


if __name__ == "__main__":
    main()
