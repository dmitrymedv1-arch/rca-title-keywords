import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch, Circle, ConnectionPatch
from matplotlib.lines import Line2D
import seaborn as sns
import io
import zipfile
import base64
from datetime import datetime
import warnings
import math
warnings.filterwarnings('ignore')

# ========== НАСТРОЙКИ ПО УМОЛЧАНИЮ ==========
# Настройка Matplotlib для научных публикаций
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'axes.linewidth': 1.5,
    'axes.edgecolor': 'black',
    'axes.facecolor': 'white',
    'figure.facecolor': 'white',
    'figure.edgecolor': 'black',
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'black',
    'grid.color': '#E0E0E0',
    'grid.linewidth': 0.5,
    'grid.alpha': 0.5,
    'lines.linewidth': 2,
    'lines.markersize': 8,
    'patch.edgecolor': 'black',
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'legend.frameon': True,
    'legend.framealpha': 1.0,
    'legend.edgecolor': 'black'
})

# Цветовые палитры для выбора
COLOR_PALETTES = {
    "Scientific (default)": ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
    "Set1": ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628', '#f781bf', '#999999'],
    "Set2": ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f', '#e5c494', '#b3b3b3'],
    "Set3": ['#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69', '#fccde5', '#d9d9d9'],
    "Tab10": ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
    "Dark2": ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d', '#666666'],
    "Paired": ['#a6cee3', '#1f78b4', '#b2df8a', '#33a02c', '#fb9a99', '#e31a1c', 
               '#fdbf6f', '#ff7f00', '#cab2d6', '#6a3d9a', '#ffff99', '#b15928']
}

# Конфигурация страницы Streamlit
st.set_page_config(
    page_title="Scientific Terms Evolution Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== АЛЬТЕРНАТИВНЫЙ КОД ДЛЯ adjust_text ==========
def adjust_text_custom(texts, ax=None, expand_points=(1.2, 1.2), 
                      force_text=(0.5, 0.5), force_points=(0.5, 0.5),
                      arrowprops=None, **kwargs):
    """
    Простая альтернатива adjust_text для предотвращения перекрытия текста.
    Работает без внешних зависимостей.
    """
    if not texts:
        return
    
    if ax is None:
        ax = plt.gca()
    
    # Получаем границы графика
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_range = xlim[1] - xlim[0]
    y_range = ylim[1] - ylim[0]
    
    # Конвертируем тексты в более простую структуру
    text_info = []
    for text in texts:
        bbox = text.get_window_extent()
        bbox = bbox.transformed(ax.transData.inverted())
        text_info.append({
            'text': text,
            'bbox': bbox,
            'x': text.get_position()[0],
            'y': text.get_position()[1],
            'ha': text.get_ha(),
            'va': text.get_va(),
            'rotation': text.get_rotation()
        })
    
    # Простая эвристика: двигаем тексты, которые сильно перекрываются
    for i in range(len(text_info)):
        for j in range(i + 1, len(text_info)):
            ti = text_info[i]
            tj = text_info[j]
            
            # Проверяем перекрытие
            bbox_i = ti['bbox']
            bbox_j = tj['bbox']
            
            # Если перекрываются
            if (bbox_i.intersection(bbox_j).area > 0):
                # Вычисляем вектор смещения
                dx = ti['x'] - tj['x']
                dy = ti['y'] - tj['y']
                dist = math.sqrt(dx*dx + dy*dy) if dx != 0 or dy != 0 else 0.01
                
                if dist < 0.01:
                    dist = 0.01
                
                # Нормализуем вектор
                dx_norm = dx / dist
                dy_norm = dy / dist
                
                # Смещаем тексты
                offset = x_range * 0.01  # 1% от диапазона X
                
                # Смещаем оба текста в противоположные стороны
                new_x_i = ti['x'] + dx_norm * offset
                new_y_i = ti['y'] + dy_norm * offset
                new_x_j = tj['x'] - dx_norm * offset
                new_y_j = tj['y'] - dy_norm * offset
                
                # Обновляем позиции
                ti['text'].set_position((new_x_i, new_y_i))
                tj['text'].set_position((new_x_j, new_y_j))
                
                # Обновляем информацию о bbox (приблизительно)
                ti['x'] = new_x_i
                ti['y'] = new_y_i
                tj['x'] = new_x_j
                tj['y'] = new_y_j

# ========== ФУНКЦИИ ДЛЯ АНАЛИЗА ==========
def create_dataframe_from_text(text):
    """Create DataFrame from entered text"""
    try:
        # Split rows
        lines = text.strip().split('\n')
        
        # Process each row
        data = []
        for line in lines:
            if line.strip():
                parts = line.split('\t')
                if len(parts) >= 10:
                    try:
                        data.append({
                            'Title term': parts[0].strip(),
                            'Variants': parts[1].strip(),
                            'Type': parts[2].strip(),
                            'Analyzed count': float(parts[3]),
                            'Reference count': float(parts[4]),
                            'Citing Count': float(parts[5]),
                            'Analyzed norm count': float(parts[6]),
                            'Reference norm count': float(parts[7]),
                            'Citing norm Count': float(parts[8]),
                            'Total norm count': float(parts[9])
                        })
                    except ValueError as e:
                        st.warning(f"Skipping invalid row: {line[:50]}... Error: {e}")
                        continue
        
        if not data:
            st.error("No valid data rows found.")
            return None
            
        df = pd.DataFrame(data)
        
        if len(df) > 0:
            # Add additional metrics
            df = calculate_additional_metrics(df)
            return df
        else:
            st.error("DataFrame created but empty.")
            return None
    
    except Exception as e:
        st.error(f"Data processing error: {e}")
        st.error("Please check your data format. Each line should have 10 tab-separated values.")
        return None

def calculate_additional_metrics(df):
    """Calculate additional metrics for analysis"""
    # Transfer Index (Citing/Reference)
    epsilon = 0.001  # to avoid division by zero
    df['Transfer Index'] = df['Citing norm Count'] / (df['Reference norm count'] + epsilon)
    
    # External vs internal language
    df['Externality Score'] = (df['Reference norm count'] + df['Citing norm Count']) - df['Analyzed norm count']
    
    # Term stability
    norms = df[['Analyzed norm count', 'Reference norm count', 'Citing norm Count']].values
    df['Stability'] = 1 - (np.std(norms, axis=1) / (np.mean(norms, axis=1) + epsilon))
    
    # Maturity Index
    df['Maturity Index'] = df['Stability'] * df['Transfer Index'].abs()
    
    # Number of variants
    df['Variant Count'] = df['Variants'].apply(lambda x: len(str(x).split(', ')) if pd.notna(x) else 1)
    
    return df

# ========== ОБЩИЕ НАСТРОЙКИ ГРАФИКОВ ==========
def apply_scientific_style(ax, settings):
    """Apply scientific style to matplotlib axes"""
    # Set background colors
    ax.set_facecolor('white')
    
    # Set spine properties
    for spine in ax.spines.values():
        spine.set_linewidth(settings.get('axis_linewidth', 1.5))
        spine.set_color('black')
    
    # Set font properties
    ax.title.set_fontsize(settings.get('font_size_title', 14))
    ax.title.set_fontweight('bold')
    ax.xaxis.label.set_fontsize(settings.get('font_size_axes', 12))
    ax.yaxis.label.set_fontsize(settings.get('font_size_axes', 12))
    ax.xaxis.label.set_fontweight('bold')
    ax.yaxis.label.set_fontweight('bold')
    ax.tick_params(axis='both', which='major', 
                  labelsize=settings.get('font_size_ticks', 10))
    
    # Grid
    ax.grid(True, alpha=settings.get('grid_alpha', 0.3), 
            linestyle='--', linewidth=0.5)
    
    return ax

def add_labels_with_angles(ax, x_coords, y_coords, labels, angle_strategy='auto'):
    """Add labels with different angles to avoid overlap"""
    if len(x_coords) == 0 or len(y_coords) == 0 or len(labels) == 0:
        return ax
    
    texts = []
    
    if angle_strategy == 'auto':
        # Автоматический выбор угла на основе позиции
        for x, y, label in zip(x_coords, y_coords, labels):
            angle = 0  # По умолчанию горизонтально
            ha = 'center'
            va = 'center'
            
            # Определяем квадрант для выбора угла
            x_median = np.median(x_coords)
            y_median = np.median(y_coords)
            
            if x < x_median and y > y_median:
                angle = 45  # Верхний левый квадрант
                ha = 'right'
                va = 'bottom'
            elif x >= x_median and y > y_median:
                angle = -45  # Верхний правый квадрант
                ha = 'left'
                va = 'bottom'
            elif x < x_median and y <= y_median:
                angle = 45  # Нижний левый квадрант
                ha = 'right'
                va = 'top'
            else:
                angle = -45  # Нижний правый квадрант
                ha = 'left'
                va = 'top'
            
            text = ax.text(x, y, str(label), 
                          fontsize=8, alpha=0.8,
                          ha=ha, va=va,
                          rotation=angle,
                          rotation_mode='anchor')
            texts.append(text)
    
    elif angle_strategy == 'random':
        # Случайные углы для разных точек
        np.random.seed(42)  # Для воспроизводимости
        for x, y, label in zip(x_coords, y_coords, labels):
            angle = np.random.choice([0, 45, -45, 90, -90])
            ha = 'center'
            va = 'center'
            
            if angle == 0:
                ha = 'center'
                va = 'bottom'
            elif angle == 45:
                ha = 'right'
                va = 'bottom'
            elif angle == -45:
                ha = 'left'
                va = 'bottom'
            elif angle == 90:
                ha = 'center'
                va = 'center'
            elif angle == -90:
                ha = 'center'
                va = 'center'
            
            text = ax.text(x, y, str(label), 
                          fontsize=8, alpha=0.8,
                          ha=ha, va=va,
                          rotation=angle,
                          rotation_mode='anchor')
            texts.append(text)
    
    elif angle_strategy == 'radial':
        # Радиальное расположение от центра
        x_center = np.mean(x_coords)
        y_center = np.mean(y_coords)
        
        for x, y, label in zip(x_coords, y_coords, labels):
            # Вычисляем угол относительно центра
            dx = x - x_center
            dy = y - y_center
            angle = np.degrees(np.arctan2(dy, dx))
            
            # Корректируем для лучшей читаемости
            if angle > 90 or angle < -90:
                angle += 180
            
            ha = 'center'
            va = 'center'
            if abs(angle) < 45:
                ha = 'left' if dx > 0 else 'right'
                va = 'center'
            else:
                ha = 'center'
                va = 'bottom' if dy > 0 else 'top'
            
            text = ax.text(x, y, str(label), 
                          fontsize=8, alpha=0.8,
                          ha=ha, va=va,
                          rotation=angle,
                          rotation_mode='anchor')
            texts.append(text)
    
    else:  # 'horizontal' по умолчанию
        for x, y, label in zip(x_coords, y_coords, labels):
            text = ax.text(x, y, str(label), 
                          fontsize=8, alpha=0.8,
                          ha='center', va='bottom')
            texts.append(text)
    
    # Используем нашу кастомную функцию для предотвращения перекрытия
    try:
        adjust_text_custom(texts, ax=ax, 
                          expand_points=(1.2, 1.2),
                          force_text=(0.5, 0.5),
                          force_points=(0.5, 0.5))
    except Exception as e:
        st.warning(f"Label adjustment error: {e}")
        pass  # Если adjust_text_custom не работает, оставляем как есть
    
    return ax

# ========== ФУНКЦИИ ДЛЯ ПОСТРОЕНИЯ ГРАФИКОВ ==========
def plot_1_science_influence_map(df, settings):
    """1. Scientific Influence Map (Bubble Scatter Plot)"""
    # Select top-N terms for better readability
    n_terms = min(settings['n_terms'], len(df))
    df_top = df.nlargest(n_terms, 'Total norm count').copy()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data
    x = df_top['Reference norm count']
    y = df_top['Citing norm Count']
    
    # Size based on analyzed count (минимальный размер 50, максимальный 500)
    sizes = df_top['Analyzed norm count'].abs()
    if sizes.max() > 0:
        sizes = 50 + 450 * (sizes - sizes.min()) / (sizes.max() - sizes.min())
    else:
        sizes = np.full(len(df_top), 100)
    
    # Color by type
    if 'Type' in df_top.columns and df_top['Type'].notna().any():
        unique_types = df_top['Type'].dropna().unique()
        if len(unique_types) > 0:
            # Выбираем цветовую палитру
            palette_name = settings.get('color_palette', 'Scientific (default)')
            if palette_name in COLOR_PALETTES:
                colors_list = COLOR_PALETTES[palette_name]
            else:
                colors_list = COLOR_PALETTES['Scientific (default)']
            
            # Создаем словарь цветов для типов
            color_dict = {}
            for i, term_type in enumerate(unique_types):
                color_dict[term_type] = colors_list[i % len(colors_list)]
            
            # Рисуем каждый тип отдельно
            for term_type in unique_types:
                mask = df_top['Type'] == term_type
                if mask.any():
                    ax.scatter(
                        x[mask], y[mask],
                        s=sizes[mask],
                        c=[color_dict[term_type]],
                        alpha=0.7,
                        edgecolors='black',
                        linewidth=0.5,
                        label=term_type
                    )
        else:
            ax.scatter(x, y, s=sizes, alpha=0.7, edgecolors='black', linewidth=0.5,
                      color=COLOR_PALETTES['Scientific (default)'][0])
    else:
        ax.scatter(x, y, s=sizes, alpha=0.7, edgecolors='black', linewidth=0.5,
                  color=COLOR_PALETTES['Scientific (default)'][0])
    
    # Add quadrants
    x_median = x.median()
    y_median = y.median()
    ax.axhline(y=y_median, linestyle='--', color='gray', alpha=0.5, linewidth=1)
    ax.axvline(x=x_median, linestyle='--', color='gray', alpha=0.5, linewidth=1)
    
    # Add quadrant labels
    ax.text(0.02, 0.98, 'Emergent', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.text(0.98, 0.98, 'Key', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax.text(0.02, 0.02, 'Niche', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='bottom',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.text(0.98, 0.02, 'Foundation', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    # Add labels with adjustable angles
    if settings.get('show_labels', True):
        label_angle_strategy = settings.get('label_angle_strategy', 'auto')
        
        # Берем все точки для подписей
        x_coords = x.values
        y_coords = y.values
        labels = df_top['Title term'].astype(str).values
        
        # Добавляем подписи с выбранной стратегией углов
        add_labels_with_angles(ax, x_coords, y_coords, labels, label_angle_strategy)
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Normalized frequency in references', fontweight='bold')
    ax.set_ylabel('Normalized frequency in citations', fontweight='bold')
    ax.set_title('1. Scientific Influence Map of Terms\nBubble size: Frequency in analyzed work, Color: Term type', 
                fontweight='bold', pad=20)
    
    # Legend
    if 'Type' in df_top.columns and df_top['Type'].notna().any() and len(unique_types) > 0:
        ax.legend(title='Term type', fontsize=settings.get('font_size_legend', 10),
                 title_fontsize=settings.get('font_size_legend', 10) + 1,
                 frameon=True, framealpha=1.0, edgecolor='black',
                 loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout()
    return fig

def plot_2_transfer_index(df, settings):
    """2. Term Transfer Index (Bar Chart)"""
    # Top terms by Transfer Index (only those with reference > 0)
    df_valid = df[df['Reference norm count'] > 0].copy()
    
    if len(df_valid) == 0:
        # Create empty figure
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, 'No data for Transfer Index calculation\n(need Reference norm count > 0)', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('2. Term Transfer Index', fontweight='bold')
        apply_scientific_style(ax, settings)
        plt.tight_layout()
        return fig
    
    n_terms = min(settings['n_terms_bar'], len(df_valid))
    df_top = df_valid.nlargest(n_terms, 'Transfer Index').copy()
    df_top = df_top.sort_values('Transfer Index', ascending=True)  # For horizontal bars
    
    # Create figure with dynamic height
    height = max(6, 0.3 * n_terms)
    fig, ax = plt.subplots(figsize=(10, height))
    
    # Prepare data
    y_pos = np.arange(len(df_top))
    values = df_top['Transfer Index'].values
    
    # Color by type if available
    if 'Type' in df_top.columns and df_top['Type'].notna().any():
        unique_types = df_top['Type'].dropna().unique()
        if len(unique_types) > 0:
            palette_name = settings.get('color_palette', 'Scientific (default)')
            colors_list = COLOR_PALETTES.get(palette_name, COLOR_PALETTES['Scientific (default)'])
            
            color_dict = {}
            for i, term_type in enumerate(unique_types):
                color_dict[term_type] = colors_list[i % len(colors_list)]
            
            colors = [color_dict.get(t, colors_list[0]) for t in df_top['Type'].fillna('Unknown')]
        else:
            colors = COLOR_PALETTES['Scientific (default)'][0]
    else:
        colors = COLOR_PALETTES['Scientific (default)'][0]
    
    # Create horizontal bars
    bars = ax.barh(y_pos, values, color=colors, alpha=0.8, edgecolor='black')
    
    # Add vertical line at 1 (balance point)
    ax.axvline(x=1, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.text(1, len(df_top) * 0.95, 'Balance (Citing = Reference)', 
           fontsize=10, color='red', ha='center', va='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, values)):
        width = bar.get_width()
        ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, 
               f'{value:.2f}', va='center', fontsize=9)
    
    # Set y-axis labels (term names)
    ax.set_yticks(y_pos)
    
    # Wrap long term names
    y_labels = []
    for term in df_top['Title term']:
        if isinstance(term, str) and len(term) > 30:
            y_labels.append(term[:27] + '...')
        else:
            y_labels.append(str(term))
    
    ax.set_yticklabels(y_labels, fontsize=settings.get('font_size_ticks', 9))
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Transfer Index (Citing / Reference)', fontweight='bold')
    ax.set_ylabel('Term', fontweight='bold')
    ax.set_title('2. Term Transfer Index\nComparison of frequency in citing works relative to references', 
                fontweight='bold', pad=20)
    
    # Add legend for types if available
    if 'Type' in df_top.columns and df_top['Type'].notna().any() and len(unique_types) > 0:
        legend_elements = []
        for term_type in unique_types[:8]:  # Limit to 8 types
            legend_elements.append(Patch(facecolor=color_dict[term_type], 
                                       edgecolor='black', label=term_type))
        
        if legend_elements:
            ax.legend(handles=legend_elements, title='Term type',
                     fontsize=settings.get('font_size_legend', 9),
                     title_fontsize=settings.get('font_size_legend', 9) + 1,
                     frameon=True, framealpha=1.0, edgecolor='black',
                     loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout()
    return fig

def plot_3_term_evolution(df, settings):
    """3. Top Terms Evolution (Multi-line Chart)"""
    # Top terms by Total norm count
    n_terms = min(settings['n_terms_line'], len(df))
    top_terms = df.nlargest(n_terms, 'Total norm count')['Title term'].tolist()
    df_top = df[df['Title term'].isin(top_terms)].copy()
    
    # Create figure with dynamic height
    height = max(6, 0.4 * n_terms)
    fig, ax = plt.subplots(figsize=(12, height))
    
    # Prepare stages
    stages = ['Reference', 'Analyzed', 'Citing']
    stage_cols = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
    
    # Check which columns are available
    available_stages = []
    available_cols = []
    for stage, col in zip(stages, stage_cols):
        if col in df_top.columns:
            available_stages.append(stage)
            available_cols.append(col)
    
    if len(available_stages) < 2:
        # Not enough data
        ax.text(0.5, 0.5, 'Insufficient data for evolution plot\n(need at least 2 stages)', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('3. Evolution of Top Terms', fontweight='bold')
        apply_scientific_style(ax, settings)
        plt.tight_layout()
        return fig
    
    x_pos = np.arange(len(available_stages))
    
    # Color palette
    palette_name = settings.get('color_palette', 'Scientific (default)')
    colors_list = COLOR_PALETTES.get(palette_name, COLOR_PALETTES['Scientific (default)'])
    
    # Plot each term
    for i, (idx, row) in enumerate(df_top.iterrows()):
        term = row['Title term']
        values = [row[col] for col in available_cols]
        
        # Choose color and line style based on type if available
        if 'Type' in row and pd.notna(row['Type']):
            # Use color based on type
            type_idx = hash(row['Type']) % len(colors_list)
            color = colors_list[type_idx]
            
            # Line style based on type
            line_style = '-'  # solid by default
        else:
            color = colors_list[i % len(colors_list)]
            line_style = '-'
        
        # Plot line with markers
        line = ax.plot(x_pos, values, marker='o', markersize=8, 
                      color=color, linestyle=line_style, 
                      linewidth=2, alpha=0.8, label=term)
    
    # Set x-axis labels
    ax.set_xticks(x_pos)
    stage_labels = []
    for stage in available_stages:
        if stage == 'Reference':
            stage_labels.append('References\n(Foundation)')
        elif stage == 'Analyzed':
            stage_labels.append('Analyzed\n(Current Work)')
        elif stage == 'Citing':
            stage_labels.append('Citing\n(Development)')
        else:
            stage_labels.append(stage)
    
    ax.set_xticklabels(stage_labels, fontsize=settings.get('font_size_axes', 11))
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Scientific Stage', fontweight='bold')
    ax.set_ylabel('Normalized Frequency', fontweight='bold')
    ax.set_title(f'3. Evolution of Top {len(df_top)} Terms\nDynamics of normalized frequency across stages', 
                fontweight='bold', pad=20)
    
    # Legend (place outside)
    ax.legend(fontsize=settings.get('font_size_legend', 9),
             frameon=True, framealpha=1.0, edgecolor='black',
             loc='upper left', bbox_to_anchor=(1.02, 1),
             title='Terms', title_fontsize=settings.get('font_size_legend', 9) + 1)
    
    plt.tight_layout()
    return fig

def plot_4_externality_score(df, settings):
    """4. Internal vs External Language Contrast (Diverging Bar Chart)"""
    # Sort by absolute Externality Score
    df['Abs Score'] = df['Externality Score'].abs()
    n_terms = min(settings['n_terms_bar'], len(df))
    df_top = df.nlargest(n_terms, 'Abs Score').copy()
    df_top = df_top.sort_values('Externality Score', ascending=True)  # For horizontal bars
    
    # Create figure with dynamic height
    height = max(6, 0.3 * n_terms)
    fig, ax = plt.subplots(figsize=(10, height))
    
    # Prepare data
    y_pos = np.arange(len(df_top))
    values = df_top['Externality Score'].values
    
    # Color based on sign
    colors = []
    for value in values:
        if value >= 0:
            colors.append('#2ca02c')  # Green for external language
        else:
            colors.append('#d62728')  # Red for internal language
    
    # Create horizontal bars
    bars = ax.barh(y_pos, values, color=colors, alpha=0.8, edgecolor='black')
    
    # Add vertical line at 0
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.text(0, len(df_top) * 0.95, 'Balance Point', 
           fontsize=10, color='black', ha='center', va='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, values)):
        width = bar.get_width()
        ha = 'left' if width >= 0 else 'right'
        x_pos = width + 0.02 if width >= 0 else width - 0.02
        ax.text(x_pos, bar.get_y() + bar.get_height()/2, 
               f'{value:.3f}', va='center', ha=ha, fontsize=9)
    
    # Set y-axis labels (term names)
    ax.set_yticks(y_pos)
    
    # Wrap long term names
    y_labels = []
    for term in df_top['Title term']:
        if isinstance(term, str) and len(term) > 30:
            y_labels.append(term[:27] + '...')
        else:
            y_labels.append(str(term))
    
    ax.set_yticklabels(y_labels, fontsize=settings.get('font_size_ticks', 9))
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Externality Score (Reference+Citing - Analyzed)', fontweight='bold')
    ax.set_ylabel('Term', fontweight='bold')
    ax.set_title('4. Contrast: External vs Internal Language\nPositive values: field terms, Negative values: author terms', 
                fontweight='bold', pad=20)
    
    # Add custom legend
    external_patch = Patch(facecolor='#2ca02c', edgecolor='black', 
                          label='External language (field terms)')
    internal_patch = Patch(facecolor='#d62728', edgecolor='black', 
                          label='Internal language (author terms)')
    ax.legend(handles=[external_patch, internal_patch],
             fontsize=settings.get('font_size_legend', 9),
             frameon=True, framealpha=1.0, edgecolor='black',
             loc='upper left', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout()
    return fig

def plot_5_stability_vs_significance(df, settings):
    """5. Stability vs Significance (Scatter Plot)"""
    # Filter only significant terms
    df_filtered = df[df['Total norm count'] > 0.01].copy()
    
    if len(df_filtered) == 0:
        # Create empty figure
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, 'No significant terms for analysis\n(Total norm count > 0.01 required)', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('5. Stability vs Significance of Terms', fontweight='bold')
        apply_scientific_style(ax, settings)
        plt.tight_layout()
        return fig
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data
    x = df_filtered['Total norm count']
    y = df_filtered['Stability']
    
    # Size based on Transfer Index (absolute value)
    sizes = df_filtered['Transfer Index'].abs()
    if sizes.max() > 0:
        sizes = 50 + 450 * (sizes - sizes.min()) / (sizes.max() - sizes.min())
    else:
        sizes = np.full(len(df_filtered), 100)
    
    # Color by type
    if 'Type' in df_filtered.columns and df_filtered['Type'].notna().any():
        unique_types = df_filtered['Type'].dropna().unique()
        if len(unique_types) > 0:
            palette_name = settings.get('color_palette', 'Scientific (default)')
            colors_list = COLOR_PALETTES.get(palette_name, COLOR_PALETTES['Scientific (default)'])
            
            color_dict = {}
            for i, term_type in enumerate(unique_types):
                color_dict[term_type] = colors_list[i % len(colors_list)]
            
            colors = [color_dict.get(t, colors_list[0]) for t in df_filtered['Type'].fillna('Unknown')]
        else:
            colors = COLOR_PALETTES['Scientific (default)'][0]
    else:
        colors = COLOR_PALETTES['Scientific (default)'][0]
    
    # Scatter plot
    scatter = ax.scatter(x, y, s=sizes, c=colors, alpha=0.7, 
                        edgecolors='black', linewidth=0.5)
    
    # Add quadrants
    x_median = x.median()
    y_median = y.median()
    ax.axhline(y=y_median, linestyle='--', color='gray', alpha=0.5, linewidth=1)
    ax.axvline(x=x_median, linestyle='--', color='gray', alpha=0.5, linewidth=1)
    
    # Quadrant annotations
    ax.text(0.02, 0.98, 'Stable core', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax.text(0.98, 0.98, 'Significant innovations', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    ax.text(0.02, 0.02, 'Unstable niche', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='bottom',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.text(0.98, 0.02, 'Significant fluctuations', transform=ax.transAxes, fontsize=10,
           fontweight='bold', verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Add labels for SELECTED points only (not all)
    if settings.get('show_labels', True):
        # Выбираем точки для подписей:
        # 1. Самые значимые (по Total norm count)
        top_by_significance = df_filtered.nlargest(3, 'Total norm count')
        # 2. Самые стабильные
        top_by_stability = df_filtered.nlargest(3, 'Stability')
        # 3. С наибольшим Transfer Index
        top_by_transfer = df_filtered.nlargest(3, 'Transfer Index')
        
        # Объединяем и удаляем дубликаты
        selected_indices = pd.concat([top_by_significance, top_by_stability, top_by_transfer]).index.unique()
        selected_df = df_filtered.loc[selected_indices]
        
        if len(selected_df) > 0:
            x_coords = selected_df['Total norm count'].values
            y_coords = selected_df['Stability'].values
            labels = selected_df['Title term'].astype(str).values
            
            # Добавляем подписи только для выбранных точек
            add_labels_with_angles(ax, x_coords, y_coords, labels, 
                                  settings.get('label_angle_strategy', 'auto'))
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Overall Significance (Total norm count)', fontweight='bold')
    ax.set_ylabel('Stability (1 - σ/μ)', fontweight='bold')
    ax.set_title('5. Stability vs Significance of Terms\nBubble size: |Transfer Index|, Color: Term type', 
                fontweight='bold', pad=20)
    
    # Add legend for bubble sizes
    if 'Transfer Index' in df_filtered.columns:
        # Create size legend
        size_legend_elements = []
        size_values = [sizes.min(), np.median(sizes), sizes.max()]
        size_labels = ['Low transfer', 'Medium transfer', 'High transfer']
        
        for size, label in zip(size_values, size_labels):
            size_legend_elements.append(
                Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor='gray', markersize=np.sqrt(size/3),
                      label=label, markeredgecolor='black')
            )
        
        # Add type legend if available
        if 'Type' in df_filtered.columns and df_filtered['Type'].notna().any() and len(unique_types) > 0:
            type_legend_elements = []
            for term_type in unique_types[:5]:  # Limit to 5 types
                type_legend_elements.append(
                    Patch(facecolor=color_dict.get(term_type, 'gray'), 
                         edgecolor='black', label=term_type)
                )
            
            # Combine legends
            ax.legend(handles=type_legend_elements + size_legend_elements,
                     fontsize=settings.get('font_size_legend', 9),
                     frameon=True, framealpha=1.0, edgecolor='black',
                     loc='upper left', bbox_to_anchor=(1.02, 1),
                     title='Legend', title_fontsize=settings.get('font_size_legend', 9) + 1)
    
    plt.tight_layout()
    return fig

def plot_6_clustered_heatmap(df, settings):
    """6. Frequency Heatmap with Clustering (Heatmap)"""
    # Top terms
    n_terms = min(settings['n_terms_heatmap'], len(df))
    df_top = df.nlargest(n_terms, 'Total norm count').copy()
    
    # Create figure with dynamic height
    height = max(6, 0.25 * n_terms)
    fig, ax = plt.subplots(figsize=(12, height))
    
    # Create matrix for heatmap
    terms = df_top['Title term'].tolist()
    
    # Define metrics and their display names
    metrics_info = [
        ('Reference norm count', 'References'),
        ('Analyzed norm count', 'Analyzed'), 
        ('Citing norm Count', 'Citing')
    ]
    
    # Filter available metrics
    available_metrics = []
    available_names = []
    for metric_col, display_name in metrics_info:
        if metric_col in df_top.columns:
            available_metrics.append(metric_col)
            available_names.append(display_name)
    
    if len(available_metrics) < 1:
        # Not enough data
        ax.text(0.5, 0.5, 'No frequency data available for heatmap', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('6. Term Frequency Heatmap', fontweight='bold')
        apply_scientific_style(ax, settings)
        plt.tight_layout()
        return fig
    
    # Prepare matrix
    matrix = []
    for metric in available_metrics:
        values = df_top[metric].values
        # Normalize for better visualization
        if values.max() > values.min():
            normalized = (values - values.min()) / (values.max() - values.min())
        else:
            normalized = np.zeros_like(values)
        matrix.append(normalized)
    
    matrix = np.array(matrix).T  # Transpose for correct orientation
    
    # Create heatmap using seaborn
    if len(available_metrics) > 1 and len(terms) > 1:
        # Use selected colormap
        cmap_name = settings.get('heatmap_colorscale', 'viridis')
        cmap = plt.cm.get_cmap(cmap_name)
        
        sns.heatmap(matrix, ax=ax, cmap=cmap, 
                   xticklabels=available_names,
                   yticklabels=terms,
                   cbar_kws={'label': 'Normalized Frequency', 'shrink': 0.8},
                   linewidths=0.5, linecolor='white')
        
        # Adjust y-axis font size based on number of terms
        y_fontsize = max(6, 10 - n_terms//20)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=y_fontsize, rotation=0)
        
        # Adjust x-axis font size
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=settings.get('font_size_axes', 11), rotation=0)
        
        # Add values to cells if the setting is enabled
        if settings.get('show_heatmap_values', True):
            # Add values only if not too many cells
            if n_terms <= 30 and len(available_metrics) <= 5:
                for i in range(len(terms)):
                    for j in range(len(available_metrics)):
                        # Get original value (not normalized)
                        value = df_top.iloc[i][available_metrics[j]]
                        if not np.isnan(value):
                            # Choose text color based on cell color for better contrast
                            cell_color = matrix[i, j]
                            text_color = 'white' if cell_color > 0.6 else 'black'
                            
                            # Format value based on magnitude
                            if value >= 10:
                                formatted_value = f'{value:.0f}'
                            elif value >= 1:
                                formatted_value = f'{value:.1f}'
                            elif value >= 0.1:
                                formatted_value = f'{value:.2f}'
                            else:
                                formatted_value = f'{value:.3f}'
                            
                            ax.text(j + 0.5, i + 0.5, formatted_value,
                                   ha='center', va='center', 
                                   color=text_color, fontsize=8, fontweight='bold')
            else:
                # Add annotation that values are hidden due to size
                ax.text(0.5, 0.02, f'Values hidden: {n_terms}×{len(available_metrics)} cells', 
                       transform=ax.transAxes, ha='center', va='bottom',
                       fontsize=9, fontstyle='italic', alpha=0.7,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    else:
        ax.text(0.5, 0.5, 'Insufficient data for heatmap\n(need multiple terms and metrics)', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Title
    title = f'6. Term Frequency Heatmap\nTop {len(df_top)} terms by overall significance'
    if not settings.get('show_heatmap_values', True):
        title += ' (values hidden)'
    ax.set_title(title, fontweight='bold', pad=20)
    
    # Remove x and y axis labels (they're in the heatmap)
    ax.set_xlabel('')
    ax.set_ylabel('Terms')
    
    plt.tight_layout()
    return fig

def plot_7_type_distribution(df, settings):
    """7. Term Type Distribution (Stacked Bar + Radar)"""
    # Create subplots
    fig = plt.figure(figsize=(16, 8))
    
    # Subplot 1: Stacked Bar Chart
    ax1 = plt.subplot(121)
    
    if 'Type' in df.columns and df['Type'].notna().any():
        # Group by type and calculate sums
        type_stats = df.groupby('Type').agg({
            'Reference norm count': 'sum',
            'Analyzed norm count': 'sum',
            'Citing norm Count': 'sum'
        }).fillna(0)
        
        if len(type_stats) > 0:
            # Normalize by total sum for each type
            type_totals = type_stats.sum(axis=1)
            for col in type_stats.columns:
                type_stats[col] = type_stats[col] / (type_totals + 1e-10)
            
            # Prepare data for stacked bar
            types = type_stats.index.tolist()
            x_pos = np.arange(len(types))
            bottom = np.zeros(len(types))
            
            # Color palette
            palette_name = settings.get('color_palette', 'Scientific (default)')
            colors_list = COLOR_PALETTES.get(palette_name, COLOR_PALETTES['Scientific (default)'])
            
            # Plot each stage
            stage_cols = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
            stage_names = ['References', 'Analyzed', 'Citing']
            stage_display_names = ['References\n(Foundation)', 'Analyzed\n(Current)', 'Citing\n(Development)']
            
            available_cols = []
            available_names = []
            available_display_names = []
            
            for col, name, display_name in zip(stage_cols, stage_names, stage_display_names):
                if col in type_stats.columns:
                    available_cols.append(col)
                    available_names.append(name)
                    available_display_names.append(display_name)
            
            for i, (col, name, display_name) in enumerate(zip(available_cols, available_names, available_display_names)):
                values = type_stats[col].values
                ax1.bar(x_pos, values, bottom=bottom, 
                       color=colors_list[i % len(colors_list)],
                       alpha=0.8, edgecolor='black',
                       label=display_name)
                bottom += values
            
            # Set x-axis labels
            ax1.set_xticks(x_pos)
            
            # Wrap type names if too long
            type_labels = []
            for t in types:
                if isinstance(t, str) and len(t) > 15:
                    type_labels.append(t[:12] + '...')
                else:
                    type_labels.append(str(t))
            
            ax1.set_xticklabels(type_labels, rotation=45, ha='right', 
                               fontsize=settings.get('font_size_ticks', 10))
            
            # Add value labels for large segments
            bottom = np.zeros(len(types))
            for i, col in enumerate(available_cols):
                values = type_stats[col].values
                for j, value in enumerate(values):
                    if value > 0.1:  # Only label segments > 10%
                        ax1.text(j, bottom[j] + value/2, f'{value:.0%}',
                                ha='center', va='center', 
                                fontsize=9, fontweight='bold',
                                color='white' if value > 0.3 else 'black')
                bottom += values
            
            ax1.set_xlabel('Term Type', fontweight='bold')
            ax1.set_ylabel('Proportion', fontweight='bold')
            ax1.set_title('Distribution by Type\n(Stacked Bar Chart)', fontweight='bold', pad=20)
            
        else:
            ax1.text(0.5, 0.5, 'No valid type data for bar chart', 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=12)
            ax1.set_title('Distribution by Type', fontweight='bold')
    else:
        ax1.text(0.5, 0.5, 'Type column not available', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title('Distribution by Type', fontweight='bold')
    
    # Apply scientific style to first subplot
    ax1 = apply_scientific_style(ax1, settings)
    
    # Subplot 2: Radar Chart
    ax2 = plt.subplot(122, projection='polar')
    
    if 'Type' in df.columns and df['Type'].notna().any():
        # Calculate average values by type
        radar_metrics = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
        available_radar_metrics = [m for m in radar_metrics if m in df.columns]
        
        if len(available_radar_metrics) >= 3:
            type_means = df.groupby('Type')[available_radar_metrics].mean().fillna(0)
            
            if len(type_means) > 0:
                # Normalize values for radar chart
                type_means_norm = type_means.copy()
                for col in available_radar_metrics:
                    if type_means[col].max() > 0:
                        type_means_norm[col] = type_means[col] / type_means[col].max()
                
                # Prepare angles
                angles = np.linspace(0, 2 * np.pi, len(available_radar_metrics), endpoint=False).tolist()
                angles += angles[:1]  # Close the circle
                
                # Color palette
                palette_name = settings.get('color_palette', 'Scientific (default)')
                colors_list = COLOR_PALETTES.get(palette_name, COLOR_PALETTES['Scientific (default)'])
                
                # Plot each type
                for i, (type_name, row) in enumerate(type_means_norm.iterrows()):
                    values = row[available_radar_metrics].tolist()
                    values += values[:1]  # Close the circle
                    
                    color = colors_list[i % len(colors_list)]
                    ax2.plot(angles, values, 'o-', linewidth=2, 
                            color=color, label=type_name, markersize=6)
                    ax2.fill(angles, values, color=color, alpha=0.2)
                
                # Set category labels
                metric_labels = []
                for metric in available_radar_metrics:
                    if metric == 'Reference norm count':
                        metric_labels.append('References')
                    elif metric == 'Analyzed norm count':
                        metric_labels.append('Analyzed')
                    elif metric == 'Citing norm Count':
                        metric_labels.append('Citing')
                    else:
                        metric_labels.append(metric.replace('_norm', '').replace('_', ' '))
                
                ax2.set_xticks(angles[:-1])
                ax2.set_xticklabels(metric_labels, fontsize=settings.get('font_size_axes', 11))
                
                # Set radial grid
                ax2.set_ylim(0, 1)
                ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
                ax2.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], 
                                   fontsize=settings.get('font_size_ticks', 9))
                ax2.grid(True, alpha=0.3)
                
                ax2.set_title('Average Values by Type\n(Radar Chart)', 
                             fontweight='bold', pad=20)
                
                # Add legend
                ax2.legend(fontsize=settings.get('font_size_legend', 9),
                          frameon=True, framealpha=1.0, edgecolor='black',
                          loc='upper left', bbox_to_anchor=(1.1, 1))
                
            else:
                ax2.text(0.5, 0.5, 'No type means calculated', 
                        ha='center', va='center', transform=ax2.transAxes, fontsize=12)
                ax2.set_title('Average Values by Type', fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'Need at least 3 metrics for radar chart', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
            ax2.set_title('Average Values by Type', fontweight='bold')
    else:
        ax2.text(0.5, 0.5, 'Type column not available', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Average Values by Type', fontweight='bold')
    
    # Apply background to radar chart
    ax2.set_facecolor('white')
    
    # Main title for the whole figure
    fig.suptitle('7. Term Type Distribution Analysis', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    return fig

def plot_8_variability_analysis(df, settings):
    """8. Term Variability (Grouped Bar Chart)"""
    # Top terms by number of variants
    n_terms = min(settings['n_terms_bar'], len(df))
    df_top = df.nlargest(n_terms, 'Variant Count').copy()
    df_top = df_top.sort_values('Variant Count', ascending=False)
    
    # Create figure with dynamic height
    height = max(6, 0.25 * n_terms)
    fig, ax = plt.subplots(figsize=(14, height))
    
    # Prepare data for grouped bar chart
    x_pos = np.arange(len(df_top))
    bar_width = 0.6
    
    # Get variant counts
    variant_counts = df_top['Variant Count'].values
    
    # Color based on variant count
    colors = []
    cmap = plt.cm.get_cmap('viridis')
    norm = plt.Normalize(variant_counts.min(), variant_counts.max())
    
    for count in variant_counts:
        colors.append(cmap(norm(count)))
    
    # Create bars
    bars = ax.bar(x_pos, variant_counts, bar_width, 
                 color=colors, alpha=0.8, edgecolor='black')
    
    # Add count labels on top of bars
    for bar, count in zip(bars, variant_counts):
        height_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height_val + 0.1,
               f'{int(count)}', ha='center', va='bottom', fontsize=9)
    
    # Set x-axis labels (term names)
    ax.set_xticks(x_pos)
    
    # Wrap term names
    term_labels = []
    for term in df_top['Title term']:
        if isinstance(term, str):
            # Add line breaks for long terms
            if len(term) > 20:
                words = term.split()
                lines = []
                current_line = ""
                for word in words:
                    if len(current_line + " " + word) <= 15:
                        current_line += " " + word if current_line else word
                    else:
                        lines.append(current_line)
                        current_line = word
                if current_line:
                    lines.append(current_line)
                term_labels.append("\n".join(lines[:2]))  # Max 2 lines
            else:
                term_labels.append(term)
        else:
            term_labels.append(str(term))
    
    ax.set_xticklabels(term_labels, rotation=45, ha='right', 
                      fontsize=settings.get('font_size_ticks', 9))
    
    # Add colorbar for variant count
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label('Number of Variants', fontsize=settings.get('font_size_axes', 11))
    cbar.ax.tick_params(labelsize=settings.get('font_size_ticks', 9))
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Main Term', fontweight='bold')
    ax.set_ylabel('Number of Variants', fontweight='bold')
    ax.set_title('8. Term Variability\nTop terms by number of spelling variants', 
                fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig

def plot_9_zipf_law(df, settings):
    """9. Zipf's Law for Scientific Vocabulary (Log-Log Plot)"""
    # Sort by Total norm count
    df_sorted = df.sort_values('Total norm count', ascending=False).reset_index(drop=True)
    df_sorted['Rank'] = df_sorted.index + 1
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Theoretical Zipf curve
    max_freq = df_sorted['Total norm count'].iloc[0]
    zipf_freq = [max_freq / (i + 1) for i in range(len(df_sorted))]
    
    # Plot actual data with color gradient
    colors = df_sorted['Rank'].values
    scatter = ax.scatter(df_sorted['Rank'], df_sorted['Total norm count'],
                        c=colors, cmap=settings.get('zipf_colorscale', 'viridis'),
                        s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # Plot theoretical curve
    ax.plot(df_sorted['Rank'], zipf_freq, 'r--', linewidth=2, 
           label="Zipf's Law (theoretical)", alpha=0.8)
    
    # Define boundaries
    total_terms = len(df_sorted)
    core_boundary = min(20, total_terms // 10)
    main_boundary = min(200, total_terms // 2)
    
    # Add shaded regions
    ax.axvspan(0, core_boundary, alpha=0.1, color='green', 
              label=f'Core vocabulary (first {core_boundary} terms)')
    ax.axvspan(core_boundary, main_boundary, alpha=0.1, color='yellow',
              label=f'Main vocabulary (next {main_boundary-core_boundary} terms)')
    ax.axvspan(main_boundary, total_terms, alpha=0.1, color='lightblue',
              label=f'Long tail (remaining {total_terms-main_boundary} terms)')
    
    # Set log scale
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label('Term Rank', fontsize=settings.get('font_size_axes', 11))
    cbar.ax.tick_params(labelsize=settings.get('font_size_ticks', 9))
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Term Rank (log scale)', fontweight='bold')
    ax.set_ylabel('Normalized Frequency (log scale)', fontweight='bold')
    ax.set_title("9. Zipf Distribution of Scientific Vocabulary\nLogarithmic scales with theoretical Zipf's Law", 
                fontweight='bold', pad=20)
    
    # Legend
    ax.legend(fontsize=settings.get('font_size_legend', 9),
             frameon=True, framealpha=1.0, edgecolor='black',
             loc='upper right')
    
    plt.tight_layout()
    return fig

def plot_10_maturity_timeline(df, settings):
    """10. Scientific Maturity Index of Terms (Bubble Timeline) - CORRECTED ORDER"""
    # Select key terms using different criteria
    selected_terms = []
    
    # 1. Most significant (3 terms)
    if len(df) > 0:
        top_significant = df.nlargest(3, 'Total norm count')
        selected_terms.extend(top_significant['Title term'].tolist())
    
    # 2. Most stable (2 terms, excluding already selected)
    remaining = df[~df['Title term'].isin(selected_terms)]
    if len(remaining) > 0:
        top_stable = remaining.nlargest(2, 'Stability')
        selected_terms.extend(top_stable['Title term'].tolist())
    
    # 3. Most variable (2 terms, excluding already selected)
    remaining = df[~df['Title term'].isin(selected_terms)]
    if len(remaining) > 0:
        top_changing = remaining.nsmallest(2, 'Stability')
        selected_terms.extend(top_changing['Title term'].tolist())
    
    # 4. High transfer index (2 terms, excluding already selected)
    remaining = df[~df['Title term'].isin(selected_terms)]
    if len(remaining) > 0:
        top_transfer = remaining.nlargest(2, 'Transfer Index')
        selected_terms.extend(top_transfer['Title term'].tolist())
    
    # Remove duplicates and get data
    selected_terms = list(dict.fromkeys(selected_terms))  # Preserve order
    df_selected = df[df['Title term'].isin(selected_terms)].copy()
    
    if len(df_selected) == 0:
        # Create empty figure
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.text(0.5, 0.5, 'No data for maturity timeline', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('10. Maturity Dynamics of Key Terms', fontweight='bold')
        apply_scientific_style(ax, settings)
        plt.tight_layout()
        return fig
    
    # Create figure with dynamic height
    height = max(6, 2 * len(df_selected))
    fig, ax = plt.subplots(figsize=(14, height))
    
    # Define stages in CORRECT ORDER: Reference -> Analyzed -> Citing
    stages = ['Reference', 'Analyzed', 'Citing']
    stage_cols = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
    
    # Check which stages are available
    available_stages = []
    available_cols = []
    for stage, col in zip(stages, stage_cols):
        if col in df_selected.columns:
            available_stages.append(stage)
            available_cols.append(col)
    
    if len(available_stages) < 2:
        # Not enough stages
        ax.text(0.5, 0.5, 'Need at least 2 stages for timeline', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title('10. Maturity Dynamics of Key Terms', fontweight='bold')
        apply_scientific_style(ax, settings)
        plt.tight_layout()
        return fig
    
    # Position terms on y-axis
    y_positions = np.arange(len(df_selected))
    
    # Color palette for terms
    palette_name = settings.get('color_palette', 'Scientific (default)')
    colors_list = COLOR_PALETTES.get(palette_name, COLOR_PALETTES['Scientific (default)'])
    
    # Plot each term
    for i, (idx, row) in enumerate(df_selected.iterrows()):
        term = row['Title term']
        y_pos = y_positions[i]
        
        # Get values for available stages
        values = [row[col] for col in available_cols]
        x_pos = np.arange(len(available_stages))
        
        # Choose color for this term
        color = colors_list[i % len(colors_list)]
        
        # Plot connecting lines in CORRECT ORDER
        # Lines should connect points in order: Reference -> Analyzed -> Citing
        for j in range(len(available_stages) - 1):
            ax.plot([x_pos[j], x_pos[j + 1]], [y_pos, y_pos], 
                   color=color, linewidth=2, alpha=0.5, zorder=1)
        
        # Plot points with size based on Maturity Index
        maturity = abs(row.get('Maturity Index', 1))
        size = 100 + 400 * maturity / (df_selected['Maturity Index'].abs().max() + 1e-10)
        
        for j, (stage, value) in enumerate(zip(available_stages, values)):
            # Different marker for each stage
            if stage == 'Reference':
                marker = 's'  # square
                marker_size = size * 0.8
            elif stage == 'Analyzed':
                marker = 'o'  # circle
                marker_size = size
            else:  # 'Citing'
                marker = '^'  # triangle
                marker_size = size * 0.9
            
            ax.scatter(x_pos[j], y_pos, s=marker_size, 
                      color=color, marker=marker,
                      edgecolors='black', linewidth=1, alpha=0.8,
                      zorder=2, label=term if j == 0 else "")
            
            # Add value label
            ax.text(x_pos[j], y_pos + 0.1, f'{value:.3f}', 
                   ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Set x-axis labels
    ax.set_xticks(np.arange(len(available_stages)))
    stage_labels = []
    for stage in available_stages:
        if stage == 'Reference':
            stage_labels.append('References\n(Foundation)')
        elif stage == 'Analyzed':
            stage_labels.append('Analyzed\n(Current Work)')
        elif stage == 'Citing':
            stage_labels.append('Citing\n(Development)')
        else:
            stage_labels.append(stage)
    
    ax.set_xticklabels(stage_labels, fontsize=settings.get('font_size_axes', 11))
    
    # Set y-axis labels (term names)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(df_selected['Title term'].astype(str), 
                      fontsize=settings.get('font_size_axes', 11))
    
    # Add term type information if available
    if 'Type' in df_selected.columns:
        for i, (idx, row) in enumerate(df_selected.iterrows()):
            if pd.notna(row['Type']):
                term_type = row['Type']
                ax.text(-0.5, y_positions[i], f'({term_type})', 
                       ha='right', va='center', fontsize=9, 
                       fontstyle='italic', alpha=0.7)
    
    # Apply scientific style
    ax = apply_scientific_style(ax, settings)
    
    # Labels and title
    ax.set_xlabel('Scientific Stage', fontweight='bold')
    ax.set_ylabel('Key Terms', fontweight='bold')
    ax.set_title('10. Maturity Dynamics of Key Terms\nBubble size: |Maturity Index|, Lines show progression through stages', 
                fontweight='bold', pad=20)
    
    # Create custom legend for markers
    marker_legend_elements = [
        Line2D([0], [0], marker='s', color='w', label='Reference',
              markerfacecolor='gray', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Analyzed',
              markerfacecolor='gray', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='^', color='w', label='Citing',
              markerfacecolor='gray', markersize=10, markeredgecolor='black')
    ]
    
    # Add size legend
    size_legend_elements = []
    if 'Maturity Index' in df_selected.columns:
        size_values = [df_selected['Maturity Index'].abs().min(),
                      df_selected['Maturity Index'].abs().median(),
                      df_selected['Maturity Index'].abs().max()]
        size_labels = ['Low maturity', 'Medium maturity', 'High maturity']
        
        for size_val, label in zip(size_values, size_labels):
            size_scaled = 100 + 400 * size_val / (df_selected['Maturity Index'].abs().max() + 1e-10)
            size_legend_elements.append(
                Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor='gray', markersize=np.sqrt(size_scaled/10),
                      label=label, markeredgecolor='black')
            )
    
    # Combine legends
    ax.legend(handles=marker_legend_elements + size_legend_elements,
             fontsize=settings.get('font_size_legend', 9),
             frameon=True, framealpha=1.0, edgecolor='black',
             loc='upper left', bbox_to_anchor=(1.02, 1),
             title='Legend', title_fontsize=settings.get('font_size_legend', 9) + 1)
    
    plt.tight_layout()
    return fig

# ========== ФУНКЦИЯ ДЛЯ СОЗДАНИЯ ZIP АРХИВА ==========
def create_zip_file(figures, df, settings):
    """Create ZIP file with all graphs (Matplotlib version)"""
    zip_buffer = io.BytesIO()
    
    successful_exports = 0
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for i, current_fig in enumerate(figures, 1):
            if current_fig is not None:
                try:
                    # Save figure to bytes buffer
                    img_buffer = io.BytesIO()
                    
                    # Save with high quality settings
                    current_fig.savefig(
                        img_buffer, 
                        format='png', 
                        dpi=300,  # High DPI for publication quality
                        bbox_inches='tight',
                        facecolor='white',
                        edgecolor='black',
                        pad_inches=0.1
                    )
                    img_buffer.seek(0)
                    
                    # Save to ZIP
                    filename = f"graph_{i:02d}.png"
                    zip_file.writestr(filename, img_buffer.read())
                    successful_exports += 1
                    
                    # Close figure to free memory
                    plt.close(current_fig)
                    
                except Exception as e:
                    # Create error placeholder
                    error_text = f"Error exporting graph {i}: {str(e)[:200]}"
                    img_bytes = error_text.encode('utf-8')
                    filename = f"graph_{i:02d}_ERROR.txt"
                    zip_file.writestr(filename, img_bytes)
                    
                    # Try to close figure anyway
                    try:
                        plt.close(current_fig)
                    except:
                        pass
        
        # Save settings
        settings_text = "SETTINGS USED FOR ANALYSIS:\n"
        settings_text += "=" * 40 + "\n"
        for key, value in settings.items():
            settings_text += f"{key}: {value}\n"
        
        zip_file.writestr("settings.txt", settings_text)
        
        # Save data summary
        summary = f"""SCIENTIFIC TERMS EVOLUTION ANALYSIS
{"=" * 50}
Generation date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total terms analyzed: {len(df)}
Graphs successfully exported as PNG: {successful_exports}

DATA SUMMARY:
- Average stability: {df['Stability'].mean():.3f}
- Average transfer index: {df[df['Reference norm count'] > 0]['Transfer Index'].median():.3f}
- Number of term types: {len(df['Type'].unique()) if 'Type' in df.columns else 'N/A'}
- Range of total significance: {df['Total norm count'].min():.4f} - {df['Total norm count'].max():.4f}
- Total terms with variants: {(df['Variant Count'] > 1).sum() if 'Variant Count' in df.columns else 'N/A'}

LIST OF GRAPHS:
1. Scientific Influence Map of Terms
2. Term Transfer Index
3. Evolution of Top Terms
4. Contrast: External vs Internal Language
5. Stability vs Significance of Terms
6. Term Frequency Heatmap
7. Term Type Distribution
8. Term Variability
9. Zipf Distribution of Scientific Vocabulary
10. Maturity Dynamics of Key Terms

EXPORT QUALITY:
- All graphs exported as PNG with 300 DPI
- White background suitable for publications
- Black borders and clear typography
- Vector-like quality suitable for printing

RECOMMENDATIONS FOR SCIENTIFIC PUBLICATION:
- Graphs 1, 4, 5 are most informative for discussion
- Graph 9 shows fundamental linguistic properties
- Use graphs 3 and 10 to illustrate dynamics
- Consider using colorblind-friendly palettes for accessibility

GRAPH-SPECIFIC NOTES:
1. Influence Map: Bubble size = Analyzed frequency, Quadrants show term roles
2. Transfer Index: Values >1 indicate citing > references
3. Term Evolution: Shows progression through scientific stages
4. Externality: Positive = field terms, Negative = author terms
5. Stability-Significance: Top-right quadrant = important innovations
6. Heatmap: Color intensity shows normalized frequency
7. Type Distribution: Stacked bar + radar for comprehensive view
8. Variability: Shows terms with multiple spellings/variants
9. Zipf's Law: Shows vocabulary distribution pattern
10. Maturity Timeline: CORRECTED ORDER: Reference -> Analyzed -> Citing"""
        
        zip_file.writestr("README.txt", summary)
        
        # Also save a simplified CSV of the data
        df_simple = df.copy()
        essential_cols = ['Title term', 'Type', 'Analyzed norm count', 
                         'Reference norm count', 'Citing norm Count', 
                         'Total norm count', 'Transfer Index', 'Stability',
                         'Externality Score', 'Maturity Index', 'Variant Count']
        available_cols = [col for col in essential_cols if col in df_simple.columns]
        df_simple = df_simple[available_cols]
        csv_data = df_simple.to_csv(index=False, encoding='utf-8')
        zip_file.writestr("data_summary.csv", csv_data)
    
    zip_buffer.seek(0)
    return zip_buffer

# ========== ОСНОВНОЙ ИНТЕРФЕЙС STREAMLIT ==========
def main():
    # Заголовок приложения
    st.title("📊 Scientific Terms Evolution Analysis")
    st.markdown("---")
    
    # Initialize session state
    if 'settings' not in st.session_state:
        st.session_state['settings'] = {
            'n_terms': 100,
            'n_terms_bar': 30,
            'n_terms_line': 10,
            'n_terms_heatmap': 50,
            'font_size_title': 14,
            'font_size_labels': 12,
            'font_size_axes': 11,
            'font_size_ticks': 10,
            'font_size_legend': 10,
            'bubble_size_max': 40,
            'color_palette': 'Scientific (default)',
            'heatmap_colorscale': 'viridis',
            'zipf_colorscale': 'viridis',
            'show_labels': True,
            'label_angle_strategy': 'auto',
            'grid_alpha': 0.3,
            'axis_linewidth': 1.5,
            'show_heatmap_values': True
        }
    
    # Sidebar with settings
    with st.sidebar:
        st.markdown("## ⚙️ Visualization Settings")
        
        # Number of terms settings
        st.markdown("### 📊 Number of Terms")
        st.session_state['settings']['n_terms'] = st.slider(
            "Scatter plots (max terms)", 10, 500, 100, 10,
            help="Maximum number of terms to display in scatter plots"
        )
        
        st.session_state['settings']['n_terms_bar'] = st.slider(
            "Bar charts (max terms)", 10, 100, 30, 5,
            help="Maximum number of terms to display in bar charts"
        )
        
        st.session_state['settings']['n_terms_line'] = st.slider(
            "Line charts (max terms)", 5, 50, 10, 1,
            help="Maximum number of terms to display in line charts"
        )
        
        st.session_state['settings']['n_terms_heatmap'] = st.slider(
            "Heatmap (max terms)", 10, 100, 50, 5,
            help="Maximum number of terms to display in heatmap"
        )
        
        # Font size settings
        st.markdown("### 🔤 Font Sizes")
        st.session_state['settings']['font_size_title'] = st.slider(
            "Title font size", 10, 24, 14, 1
        )
        st.session_state['settings']['font_size_labels'] = st.slider(
            "Labels font size", 8, 20, 12, 1
        )
        st.session_state['settings']['font_size_axes'] = st.slider(
            "Axes font size", 8, 20, 11, 1
        )
        st.session_state['settings']['font_size_ticks'] = st.slider(
            "Tick font size", 6, 16, 10, 1
        )
        st.session_state['settings']['font_size_legend'] = st.slider(
            "Legend font size", 8, 20, 10, 1
        )
        
        # Visual settings
        st.markdown("### 🎨 Visual Settings")
        st.session_state['settings']['bubble_size_max'] = st.slider(
            "Maximum bubble size", 10, 100, 40, 5
        )
        
        st.session_state['settings']['color_palette'] = st.selectbox(
            "Color palette",
            list(COLOR_PALETTES.keys()),
            index=0
        )
        
        st.session_state['settings']['heatmap_colorscale'] = st.selectbox(
            "Heatmap colorscale",
            ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'coolwarm', 'RdBu_r', 'YlOrRd'],
            index=0
        )
        
        st.session_state['settings']['zipf_colorscale'] = st.selectbox(
            "Zipf plot colorscale",
            ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'rainbow', 'jet'],
            index=0
        )
        
        st.session_state['settings']['show_labels'] = st.checkbox(
            "Show term labels on scatter plots", value=True
        )
        
        # Label angle strategy
        st.session_state['settings']['label_angle_strategy'] = st.selectbox(
            "Label angle strategy",
            ['auto', 'horizontal', 'random', 'radial'],
            index=0,
            help="How to angle labels to avoid overlap"
        )
        
        # Grid and line settings
        st.session_state['settings']['grid_alpha'] = st.slider(
            "Grid transparency", 0.0, 1.0, 0.3, 0.05
        )
        
        st.session_state['settings']['axis_linewidth'] = st.slider(
            "Axis line width", 0.5, 3.0, 1.5, 0.1
        )
        
        st.markdown("---")
        st.markdown("### 📌 Instructions")
        st.markdown("""
        1. **Paste data** in TSV format in the input field
        2. **Click button** "PROCESS DATA AND CREATE GRAPHS"
        3. **Wait** for data processing and graph creation
        4. **Use tabs** to view different visualizations
        5. **Adjust settings** in the sidebar for customization
        6. **Download all graphs** in ZIP archive if needed
        
        ---
        
        **Example data:**
        ```
        cell\tcell, cells\tcontent\t6\t1486\t205\t0.6\t0.3897\t0.2625\t0.7722
        oxide\toxidation, oxide\tcontent\t6\t1604\t194\t0.6\t0.4207\t0.2484\t0.7891
        ```
        
        ---
        
        **Key Features:**
        - All graphs exported as high-quality PNG (300 DPI)
        - Scientific styling with white background
        - Adjustable label angles to avoid overlap
        - Correct timeline order: Reference → Analyzed → Citing
        - Partial labeling for clarity in crowded plots
        - No external dependencies required for adjust-text
        """)
        
        # About the app
        st.markdown("---")
        st.markdown("### ℹ️ About the App")
        st.markdown("""
        Scientific terms evolution analysis enables:
        - Identifying key concepts in scientific fields
        - Analyzing term usage dynamics
        - Evaluating scientific impact
        - Investigating linguistic patterns
        
        All graphs are optimized for scientific publications.
        Matplotlib ensures reliable PNG export.
        Custom text adjustment algorithm avoids external dependencies.
        """)
        
        st.markdown(f"*Version 4.0 • {datetime.now().year}*")

        # Visual settings
        st.markdown("### 🎨 Visual Settings")
        st.session_state['settings']['bubble_size_max'] = st.slider(
            "Maximum bubble size", 10, 100, 40, 5
        )
        
        st.session_state['settings']['color_palette'] = st.selectbox(
            "Color palette",
            list(COLOR_PALETTES.keys()),
            index=0
        )
        
        st.session_state['settings']['heatmap_colorscale'] = st.selectbox(
            "Heatmap colorscale",
            ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'coolwarm', 'RdBu_r', 'YlOrRd'],
            index=0
        )
        
        st.session_state['settings']['zipf_colorscale'] = st.selectbox(
            "Zipf plot colorscale",
            ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'rainbow', 'jet'],
            index=0
        )
        
        st.session_state['settings']['show_labels'] = st.checkbox(
            "Show term labels on scatter plots", value=True
        )
        
        # НОВЫЙ ВИДЖЕТ ДЛЯ HEATMAP
        st.session_state['settings']['show_heatmap_values'] = st.checkbox(
            "Show values in heatmap cells", value=True,
            help="Display normalized frequency values in each cell of the heatmap"
        )
    
    # Label angle strategy
    st.session_state['settings']['label_angle_strategy'] = st.selectbox(
        "Label angle strategy",
        ['auto', 'horizontal', 'random', 'radial'],
        index=0,
        help="How to angle labels to avoid overlap"
    )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📋 Data Input")
        st.markdown("""
        **Data format:** TSV (tab-separated values)
        
        **Required columns:** Title term, Variants, Type, Analyzed count, Reference count, Citing Count, 
        Analyzed norm count, Reference norm count, Citing norm Count, Total norm count
        
        **Example row:**
        ```
        cell\tcell, cells\tcontent\t6\t1486\t205\t0.6\t0.3897\t0.2625\t0.7722
        ```
        """)
        
        # Text input for data
        data_text = st.text_area(
            "Paste data:",
            height=200,
            placeholder="cell\tcell, cells\tcontent\t6\t1486\t205\t0.6\t0.3897\t0.2625\t0.7722\noxide\toxidation, oxide\tcontent\t6\t1604\t194\t0.6\t0.4207\t0.2484\t0.7891\nhydrogen\thydrocarbon, hydrogen, hydrothermal, hydroxide, hydroxides\tcontent\t1\t343\t180\t0.1\t0.09\t0.2305\t0.3405",
            help="Paste data in TSV format. Each row - separate term."
        )
    
    with col2:
        st.markdown("### ⚡ Control Panel")
        
        # Button for processing data
        if st.button("📈 PROCESS DATA AND CREATE GRAPHS", 
                    type="primary", 
                    use_container_width=True):
            
            if not data_text.strip():
                st.error("❌ Please enter data for analysis.")
            else:
                with st.spinner("🔍 Processing data..."):
                    # Process data
                    df = create_dataframe_from_text(data_text)
                    
                    if df is not None:
                        # Save data in session
                        st.session_state['df'] = df
                        st.session_state['data_processed'] = True
                        
                        # Show statistics
                        st.success(f"✅ Successfully loaded {len(df)} terms")
                        
                        # Display statistics
                        st.markdown("### 📊 Data Statistics")
                        col_stat1, col_stat2, col_stat3 = st.columns(3)
                        
                        with col_stat1:
                            st.metric("Total terms", len(df))
                            if 'Type' in df.columns:
                                st.metric("Term types", len(df['Type'].dropna().unique()))
                            else:
                                st.metric("Term types", "N/A")
                        
                        with col_stat2:
                            st.metric("Average stability", f"{df['Stability'].mean():.3f}")
                            st.metric("Max significance", f"{df['Total norm count'].max():.3f}")
                        
                        with col_stat3:
                            trans_idx = df[df['Reference norm count'] > 0]['Transfer Index'].median()
                            st.metric("Average transfer index", f"{trans_idx:.3f}")
                            st.metric("Significance range", 
                                     f"{df['Total norm count'].min():.4f} - {df['Total norm count'].max():.4f}")
                        
                        # Show data table
                        with st.expander("📋 View data", expanded=False):
                            st.dataframe(df, use_container_width=True)
        
        st.markdown("---")
        
        # Button for downloading all graphs
        if 'data_processed' in st.session_state and st.session_state['data_processed']:
            if st.button("📥 DOWNLOAD ALL GRAPHS (ZIP)", 
                        use_container_width=True,
                        type="secondary"):
                
                with st.spinner("🗜️ Creating ZIP archive..."):
                    # Create all graphs
                    figures = []
                    df = st.session_state['df']
                    settings = st.session_state['settings']
                    
                    figures.append(plot_1_science_influence_map(df, settings))
                    figures.append(plot_2_transfer_index(df, settings))
                    figures.append(plot_3_term_evolution(df, settings))
                    figures.append(plot_4_externality_score(df, settings))
                    figures.append(plot_5_stability_vs_significance(df, settings))
                    figures.append(plot_6_clustered_heatmap(df, settings))
                    figures.append(plot_7_type_distribution(df, settings))
                    figures.append(plot_8_variability_analysis(df, settings))
                    figures.append(plot_9_zipf_law(df, settings))
                    figures.append(plot_10_maturity_timeline(df, settings))
                    
                    # Create ZIP archive
                    zip_buffer = create_zip_file(figures, df, settings)
                    
                    # Create download button
                    b64 = base64.b64encode(zip_buffer.getvalue()).decode()
                    filename = f"scientific_terms_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
                    
                    href = f'<a href="data:application/zip;base64,{b64}" download="{filename}">⬇️ Download ZIP Archive</a>'
                    st.markdown(href, unsafe_allow_html=True)
    
    # Separator
    st.markdown("---")
    
    # Display graphs if data processed
    if 'data_processed' in st.session_state and st.session_state['data_processed']:
        df = st.session_state['df']
        settings = st.session_state['settings']
        
        st.markdown("## 📈 Visualization Results")
        
        # Create tabs for different graphs
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
            "1️⃣ Influence Map", "2️⃣ Transfer Index", "3️⃣ Term Evolution",
            "4️⃣ External vs Internal", "5️⃣ Stability vs Significance",
            "6️⃣ Heatmap", "7️⃣ Type Distribution", "8️⃣ Variability",
            "9️⃣ Zipf's Law", "🔟 Maturity Dynamics"
        ])
        
        with tab1:
            fig1 = plot_1_science_influence_map(df, settings)
            if fig1:
                st.pyplot(fig1)
                plt.close(fig1)
            else:
                st.warning("Could not create graph 1")
        
        with tab2:
            fig2 = plot_2_transfer_index(df, settings)
            if fig2:
                st.pyplot(fig2)
                plt.close(fig2)
            else:
                st.warning("Could not create graph 2")
        
        with tab3:
            fig3 = plot_3_term_evolution(df, settings)
            if fig3:
                st.pyplot(fig3)
                plt.close(fig3)
            else:
                st.warning("Could not create graph 3")
        
        with tab4:
            fig4 = plot_4_externality_score(df, settings)
            if fig4:
                st.pyplot(fig4)
                plt.close(fig4)
            else:
                st.warning("Could not create graph 4")
        
        with tab5:
            fig5 = plot_5_stability_vs_significance(df, settings)
            if fig5:
                st.pyplot(fig5)
                plt.close(fig5)
            else:
                st.warning("Could not create graph 5")
        
        with tab6:
            fig6 = plot_6_clustered_heatmap(df, settings)
            if fig6:
                st.pyplot(fig6)
                plt.close(fig6)
            else:
                st.warning("Could not create graph 6")
        
        with tab7:
            fig7 = plot_7_type_distribution(df, settings)
            if fig7:
                st.pyplot(fig7)
                plt.close(fig7)
            else:
                st.warning("Could not create graph 7")
        
        with tab8:
            fig8 = plot_8_variability_analysis(df, settings)
            if fig8:
                st.pyplot(fig8)
                plt.close(fig8)
            else:
                st.warning("Could not create graph 8")
        
        with tab9:
            fig9 = plot_9_zipf_law(df, settings)
            if fig9:
                st.pyplot(fig9)
                plt.close(fig9)
            else:
                st.warning("Could not create graph 9")
        
        with tab10:
            fig10 = plot_10_maturity_timeline(df, settings)
            if fig10:
                st.pyplot(fig10)
                plt.close(fig10)
            else:
                st.warning("Could not create graph 10")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; font-size: 0.9em;'>
    Scientific Terms Evolution Analysis v4.0 • No external dependencies required • 
    Custom text adjustment algorithm implemented
    </div>
    """, unsafe_allow_html=True)

# Запуск приложения
if __name__ == "__main__":
    main()

