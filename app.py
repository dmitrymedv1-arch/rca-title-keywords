import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio
import io
import zipfile
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ========== НАСТРОЙКИ ПО УМОЛЧАНИЮ ==========
# Настройка Plotly для научной графики
pio.templates.default = "plotly_white"

# Цветовые палитры для выбора
COLOR_PALETTES = {
    "Scientific (default)": ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
    "Viridis": px.colors.sequential.Viridis,
    "Plasma": px.colors.sequential.Plasma,
    "Set1": px.colors.qualitative.Set1,
    "Set2": px.colors.qualitative.Set2,
    "Set3": px.colors.qualitative.Set3,
    "Dark24": px.colors.qualitative.Dark24,
    "Light24": px.colors.qualitative.Light24,
    "Plotly": px.colors.qualitative.Plotly,
    "Bold": px.colors.qualitative.Bold,
    "Pastel": px.colors.qualitative.Pastel,
    "Prism": px.colors.qualitative.Prism,
    "Safe": px.colors.qualitative.Safe,
    "Vivid": px.colors.qualitative.Vivid
}

# Конфигурация страницы Streamlit
st.set_page_config(
    page_title="Scientific Terms Evolution Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
        
        df = pd.DataFrame(data)
        
        if len(df) > 0:
            # Add additional metrics
            df = calculate_additional_metrics(df)
            return df
        else:
            return None
    
    except Exception as e:
        st.error(f"Data processing error: {e}")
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
def apply_scientific_style(fig, settings):
    """Apply scientific style to plotly figure"""
    # Update layout with scientific style
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(
            family="Arial, sans-serif",
            size=settings['font_size_labels'],
            color="black"
        ),
        title_font_size=settings['font_size_title'],
        title_x=0.05,
        title_y=0.95,
        margin=dict(l=50, r=50, t=80, b=50),
        showlegend=True,
        legend=dict(
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=settings['font_size_legend'])
        )
    )
    
    # Update axes
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='lightgray',
        linecolor='black',
        linewidth=2,
        mirror=True,
        title_font=dict(size=settings['font_size_axes']),
        tickfont=dict(size=settings['font_size_ticks'])
    )
    
    fig.update_yaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='lightgray',
        linecolor='black',
        linewidth=2,
        mirror=True,
        title_font=dict(size=settings['font_size_axes']),
        tickfont=dict(size=settings['font_size_ticks'])
    )
    
    return fig

# ========== ФУНКЦИИ ДЛЯ ПОСТРОЕНИЯ ГРАФИКОВ ==========
def plot_1_science_influence_map(df, settings):
    """1. Scientific Influence Map (Bubble Scatter Plot)"""
    # Select top-N terms for better readability
    n_terms = min(settings['n_terms'], len(df))
    df_top = df.nlargest(n_terms, 'Total norm count')
    
    # Create absolute values for size
    df_top['Analyzed_norm_abs'] = df_top['Analyzed norm count'].abs()
    
    fig = px.scatter(
        df_top,
        x='Reference norm count',
        y='Citing norm Count',
        size='Analyzed_norm_abs',
        color='Type',
        hover_name='Title term',
        hover_data={
            'Analyzed norm count': ':.3f',
            'Reference norm count': ':.3f',
            'Citing norm Count': ':.3f',
            'Total norm count': ':.3f',
            'Transfer Index': ':.2f'
        },
        size_max=settings['bubble_size_max'],
        color_discrete_sequence=COLOR_PALETTES[settings['color_palette']],
        title='<b>1. Scientific Influence Map of Terms</b><br><i>Bubble size: Frequency in analyzed work, Color: Term type</i>',
        labels={
            'Reference norm count': 'Normalized frequency in references',
            'Citing norm Count': 'Normalized frequency in citations',
            'Type': 'Term type'
        }
    )
    
    # Add quadrants
    x_median = df_top['Reference norm count'].median()
    y_median = df_top['Citing norm Count'].median()
    
    fig.add_hline(y=y_median, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=x_median, line_dash="dash", line_color="gray", opacity=0.5)
    
    # Quadrant annotations
    fig.add_annotation(x=0.05, y=0.95, xref="paper", yref="paper",
                       text="Emergent", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.95, xref="paper", yref="paper",
                       text="Key", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.05, y=0.05, xref="paper", yref="paper",
                       text="Niche", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.05, xref="paper", yref="paper",
                       text="Foundation", showarrow=False, font=dict(size=10))
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    return fig

def plot_2_transfer_index(df, settings):
    """2. Term Transfer Index (Bar Chart)"""
    # Top terms by Transfer Index
    df_top = df[df['Reference norm count'] > 0].nlargest(settings['n_terms_bar'], 'Transfer Index')
    
    if len(df_top) == 0:
        return None
    
    fig = px.bar(
        df_top,
        x='Transfer Index',
        y='Title term',
        color='Type',
        orientation='h',
        hover_data={
            'Analyzed norm count': ':.3f',
            'Reference norm count': ':.3f',
            'Citing norm Count': ':.3f',
            'Transfer Index': ':.2f'
        },
        color_discrete_sequence=COLOR_PALETTES[settings['color_palette']],
        title='<b>2. Term Transfer Index</b><br><i>Comparison of frequency in citing works relative to references</i>',
        labels={
            'Transfer Index': 'Transfer Index (Citing/Reference)',
            'Title term': 'Term'
        }
    )
    
    # Add vertical line at 1 (equal influence)
    fig.add_vline(x=1, line_dash="dash", line_color="red", opacity=0.7,
                  annotation_text="Balance", annotation_position="top right")
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        height=600 + settings['n_terms_bar'] * 15  # Dynamic height based on number of terms
    )
    
    return fig

def plot_3_term_evolution(df, settings):
    """3. Top Terms Evolution (Multi-line Chart)"""
    # Top terms by Total norm count
    n_terms = min(settings['n_terms_line'], len(df))
    top_terms = df.nlargest(n_terms, 'Total norm count')['Title term'].tolist()
    df_top = df[df['Title term'].isin(top_terms)]
    
    # Prepare data for line chart
    evolution_data = []
    for _, row in df_top.iterrows():
        evolution_data.extend([
            {'Term': row['Title term'], 'Stage': 'Reference', 'Value': row['Reference norm count'], 'Type': row['Type']},
            {'Term': row['Title term'], 'Stage': 'Analyzed', 'Value': row['Analyzed norm count'], 'Type': row['Type']},
            {'Term': row['Title term'], 'Stage': 'Citing', 'Value': row['Citing norm Count'], 'Type': row['Type']}
        ])
    
    df_evol = pd.DataFrame(evolution_data)
    
    # Stage order
    stage_order = ['Reference', 'Analyzed', 'Citing']
    df_evol['Stage'] = pd.Categorical(df_evol['Stage'], categories=stage_order, ordered=True)
    
    fig = px.line(
        df_evol,
        x='Stage',
        y='Value',
        color='Term',
        line_dash='Type',
        markers=True,
        color_discrete_sequence=COLOR_PALETTES[settings['color_palette']],
        title='<b>3. Evolution of Top Terms</b><br><i>Dynamics of normalized frequency</i>',
        labels={
            'Value': 'Normalized frequency',
            'Stage': 'Scientific stage'
        }
    )
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        height=500 + n_terms * 10,  # Dynamic height
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02
        )
    )
    
    return fig

def plot_4_externality_score(df, settings):
    """4. Internal vs External Language Contrast (Diverging Bar Chart)"""
    # Sort by absolute Externality Score
    df['Abs Score'] = df['Externality Score'].abs()
    df_top = df.nlargest(settings['n_terms_bar'], 'Abs Score')
    
    # Define color based on sign
    df_top['Color Group'] = df_top['Externality Score'].apply(
        lambda x: 'External language (field)' if x >= 0 else 'Internal language (authors)'
    )
    
    # Color mapping
    color_discrete_map = {
        'External language (field)': '#2ca02c',
        'Internal language (authors)': '#d62728'
    }
    
    fig = px.bar(
        df_top,
        x='Externality Score',
        y='Title term',
        color='Color Group',
        orientation='h',
        hover_data={
            'Analyzed norm count': ':.3f',
            'Reference norm count': ':.3f',
            'Citing norm Count': ':.3f',
            'Type': True
        },
        color_discrete_map=color_discrete_map,
        title='<b>4. Contrast: External vs Internal Language</b><br><i>Positive values: field terms, Negative values: author terms</i>',
        labels={
            'Externality Score': 'Externality score (Reference+Citing - Analyzed)',
            'Title term': 'Term',
            'Color Group': 'Group'
        }
    )
    
    # Add vertical line at 0
    fig.add_vline(x=0, line_dash="dash", line_color="black", opacity=0.7)
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        height=600 + settings['n_terms_bar'] * 15  # Dynamic height
    )
    
    return fig

def plot_5_stability_vs_significance(df, settings):
    """5. Stability vs Significance (Scatter Plot)"""
    # Filter only significant terms
    df_filtered = df[df['Total norm count'] > 0.01]
    
    if len(df_filtered) == 0:
        return None
    
    # Select top terms for labeling
    if settings['show_labels']:
        # Get top terms by different criteria for labeling
        top_terms = pd.concat([
            df_filtered.nlargest(3, 'Total norm count'),
            df_filtered.nlargest(3, 'Stability'),
            df_filtered.assign(Transfer_Index_abs=lambda x: x['Transfer Index'].abs()).nlargest(3, 'Transfer_Index_abs')
        ]).drop_duplicates(subset=['Title term'])
    else:
        top_terms = pd.DataFrame()
    
    fig = px.scatter(
        df_filtered,
        x='Total norm count',
        y='Stability',
        color='Type',
        size='Transfer Index',
        hover_name='Title term',
        hover_data={
            'Analyzed norm count': ':.3f',
            'Reference norm count': ':.3f',
            'Citing norm Count': ':.3f',
            'Transfer Index': ':.2f',
            'Maturity Index': ':.2f'
        },
        size_max=settings['bubble_size_max'],
        color_discrete_sequence=COLOR_PALETTES[settings['color_palette']],
        title='<b>5. Stability vs Significance of Terms</b><br><i>Bubble size: Transfer Index</i>',
        labels={
            'Total norm count': 'Overall significance',
            'Stability': 'Stability (1 - σ/μ)',
            'Type': 'Term type'
        }
    )
    
    # Add term labels for top terms
    if settings['show_labels'] and len(top_terms) > 0:
        for _, row in top_terms.iterrows():
            fig.add_annotation(
                x=row['Total norm count'],
                y=row['Stability'],
                text=row['Title term'],
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-40,
                font=dict(size=settings['font_size_labels'] - 2)
            )
    
    # Add quadrant lines
    x_median = df_filtered['Total norm count'].median()
    y_median = df_filtered['Stability'].median()
    
    fig.add_hline(y=y_median, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=x_median, line_dash="dash", line_color="gray", opacity=0.5)
    
    # Quadrant annotations
    fig.add_annotation(x=0.05, y=0.95, xref="paper", yref="paper",
                       text="Stable core", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.95, xref="paper", yref="paper",
                       text="Significant\ninnovations", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.05, y=0.05, xref="paper", yref="paper",
                       text="Unstable\nniche", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.05, xref="paper", yref="paper",
                       text="Significant\nfluctuations", showarrow=False, font=dict(size=10))
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    return fig

def plot_6_clustered_heatmap(df, settings):
    """6. Frequency Heatmap with Clustering (Heatmap)"""
    # Top terms
    n_terms = min(settings['n_terms_heatmap'], len(df))
    df_top = df.nlargest(n_terms, 'Total norm count')
    
    # Create matrix for heatmap
    terms = df_top['Title term'].tolist()
    metrics = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
    
    # Normalize each column separately for better visualization
    matrix = []
    for metric in metrics:
        values = df_top[metric].values
        # Scale to 0-1
        if values.max() > 0:
            scaled = (values - values.min()) / (values.max() - values.min())
        else:
            scaled = values
        matrix.append(scaled)
    
    matrix = np.array(matrix).T  # Transpose for correct orientation
    
    # Select colorscale
    colorscale = settings['heatmap_colorscale']
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=['References', 'Analysis', 'Citations'],
        y=terms,
        colorscale=colorscale,
        hoverongaps=False,
        colorbar=dict(
            title=dict(
                text="Normalized<br>frequency",
                side="right"
            ),
            tickfont=dict(size=settings['font_size_ticks'])
        ),
        text=np.round(matrix, 3),
        texttemplate='%{text}',
        textfont={"size": settings['font_size_heatmap_text']}
    ))
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        title='<b>6. Term Frequency Heatmap</b><br><i>Top terms by overall significance</i>',
        height=300 + n_terms * 20,  # Dynamic height
        yaxis=dict(tickfont=dict(size=settings['font_size_heatmap_y'])),
        xaxis=dict(tickfont=dict(size=settings['font_size_axes']))
    )
    
    return fig

def plot_7_type_distribution(df, settings):
    """7. Term Type Distribution (Stacked Bar + Radar)"""
    # Create subplot
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('<b>Distribution by type</b>', '<b>Average values by type</b>'),
        specs=[[{"type": "bar"}, {"type": "polar"}]],
        horizontal_spacing=0.15
    )
    
    # Graph 1: Stacked Bar
    type_by_stage = df.groupby('Type').agg({
        'Reference norm count': 'sum',
        'Analyzed norm count': 'sum',
        'Citing norm Count': 'sum'
    }).reset_index()
    
    # Normalize sums
    for col in ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']:
        total = type_by_stage[col].sum()
        if total > 0:
            type_by_stage[col] = type_by_stage[col] / total
    
    # Get colors from palette
    colors = COLOR_PALETTES[settings['color_palette']]
    
    stage_names = ['References', 'Analysis', 'Citations']
    for i, (col, stage_name) in enumerate(zip(['Reference norm count', 'Analyzed norm count', 'Citing norm Count'], stage_names)):
        color_idx = i % len(colors)
        fig.add_trace(
            go.Bar(
                name=stage_name,
                x=type_by_stage['Type'],
                y=type_by_stage[col],
                marker_color=colors[color_idx],
                text=[f'{v:.1%}' for v in type_by_stage[col]],
                textposition='auto',
                textfont=dict(size=settings['font_size_labels'] - 2)
            ),
            row=1, col=1
        )
    
    # Graph 2: Radar chart
    radar_categories = ['References', 'Analysis', 'Citations']
    
    for type_idx, type_name in enumerate(df['Type'].unique()):
        type_data = df[df['Type'] == type_name]
        
        # Calculate average values
        r_values = [
            type_data['Reference norm count'].mean(),
            type_data['Analyzed norm count'].mean(),
            type_data['Citing norm Count'].mean()
        ]
        
        # Close the circle
        r_values = r_values + [r_values[0]]
        
        color_idx = type_idx % len(colors)
        
        fig.add_trace(
            go.Scatterpolar(
                name=type_name,
                r=r_values,
                theta=radar_categories + [radar_categories[0]],
                fill='toself',
                line=dict(width=2, color=colors[color_idx]),
                fillcolor=colors[color_idx].replace('rgb', 'rgba').replace(')', ', 0.3)'),
                opacity=0.6
            ),
            row=1, col=2
        )
    
    # Apply scientific style to both subplots
    fig.update_layout(
        title='<b>7. Term Type Distribution</b>',
        width=1200,
        height=500,
        barmode='stack',
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
            font=dict(size=settings['font_size_legend'])
        ),
        font=dict(
            family="Arial, sans-serif",
            size=settings['font_size_labels'],
            color="black"
        ),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    # Update axes for bar chart
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='lightgray',
        linecolor='black',
        linewidth=2,
        mirror=True,
        title_font=dict(size=settings['font_size_axes']),
        tickfont=dict(size=settings['font_size_ticks']),
        row=1, col=1
    )
    
    fig.update_yaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor='lightgray',
        linecolor='black',
        linewidth=2,
        mirror=True,
        title_font=dict(size=settings['font_size_axes']),
        tickfont=dict(size=settings['font_size_ticks']),
        row=1, col=1
    )
    
    # Update polar axes
    fig.update_polars(
        radialaxis=dict(
            visible=True,
            gridcolor='lightgray',
            linecolor='black',
            linewidth=2,
            tickfont=dict(size=settings['font_size_ticks'])
        ),
        angularaxis=dict(
            gridcolor='lightgray',
            linecolor='black',
            linewidth=2,
            tickfont=dict(size=settings['font_size_ticks'])
        ),
        bgcolor='white'
    )
    
    return fig

def plot_8_variability_analysis(df, settings):
    """8. Term Variability (Grouped Bar Chart)"""
    # Top terms by number of variants
    n_terms = min(settings['n_terms_bar'], len(df))
    df_top = df.nlargest(n_terms, 'Variant Count')
    
    # Prepare data for grouped bar chart
    variability_data = []
    for _, row in df_top.iterrows():
        variants = str(row['Variants']).split(', ')
        main_term = row['Title term']
        
        for i, variant in enumerate(variants[:5]):  # Limit to 5 variants
            variability_data.append({
                'Term': main_term,
                'Variant': variant.strip(),
                'Variant Index': i + 1
            })
    
    df_var = pd.DataFrame(variability_data)
    
    fig = px.bar(
        df_var,
        x='Term',
        y='Variant Index',
        color='Variant',
        color_discrete_sequence=COLOR_PALETTES[settings['color_palette']],
        title='<b>8. Term Variability</b><br><i>Top terms by number of variants</i>',
        labels={
            'Term': 'Main term',
            'Variant Index': 'Number of variants',
            'Variant': 'Variant spelling'
        },
        category_orders={'Term': df_top['Title term'].tolist()}
    )
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        xaxis_tickangle=-45,
        height=500 + n_terms * 10,  # Dynamic height
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
            font=dict(size=settings['font_size_legend'] - 2)
        )
    )
    
    return fig

def plot_9_zipf_law(df, settings):
    """9. Zipf's Law for Scientific Vocabulary (Log-Log Plot)"""
    # Sort by Total norm count
    df_sorted = df.sort_values('Total norm count', ascending=False).reset_index(drop=True)
    df_sorted['Rank'] = df_sorted.index + 1
    
    # Theoretical Zipf curve
    max_freq = df_sorted['Total norm count'].iloc[0]
    zipf_freq = [max_freq / (i + 1) for i in range(len(df_sorted))]
    
    fig = go.Figure()
    
    # Actual data
    fig.add_trace(go.Scatter(
        x=df_sorted['Rank'],
        y=df_sorted['Total norm count'],
        mode='markers',
        name='Actual data',
        marker=dict(
            size=6,
            color=df_sorted.index,
            colorscale=settings['zipf_colorscale'],
            showscale=True,
            colorbar=dict(
                title="Sequence<br>number",
                tickfont=dict(size=settings['font_size_ticks'])
            )
        ),
        text=df_sorted['Title term'],
        hoverinfo='text+x+y'
    ))
    
    # Theoretical curve
    fig.add_trace(go.Scatter(
        x=df_sorted['Rank'],
        y=zipf_freq,
        mode='lines',
        name="Zipf's Law (theoretical)",
        line=dict(color='red', dash='dash', width=2)
    ))
    
    # Define boundaries
    total_terms = len(df_sorted)
    core_boundary = min(20, total_terms // 10)
    main_boundary = min(200, total_terms // 2)
    
    # Add area annotations
    fig.add_vrect(
        x0=0, x1=core_boundary,
        fillcolor="green", opacity=0.1,
        layer="below", line_width=0,
        annotation_text=f"Core vocabulary<br>(first {core_boundary} terms)",
        annotation_position="top left",
        annotation_font_size=10
    )
    
    fig.add_vrect(
        x0=core_boundary, x1=main_boundary,
        fillcolor="yellow", opacity=0.1,
        layer="below", line_width=0,
        annotation_text=f"Main vocabulary<br>(next {main_boundary-core_boundary})",
        annotation_position="top left",
        annotation_font_size=10
    )
    
    fig.add_vrect(
        x0=main_boundary, x1=total_terms,
        fillcolor="lightblue", opacity=0.1,
        layer="below", line_width=0,
        annotation_text=f"Long tail<br>(remaining {total_terms-main_boundary})",
        annotation_position="top left",
        annotation_font_size=10
    )
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        title='<b>9. Zipf Distribution of Scientific Vocabulary</b><br><i>Logarithmic scales</i>',
        width=1000,
        height=700,
        xaxis_type="log",
        yaxis_type="log",
        xaxis_title="Term rank (log)",
        yaxis_title="Normalized frequency (log)",
        showlegend=True
    )
    
    return fig

def plot_10_maturity_timeline(df, settings):
    """10. Scientific Maturity Index of Terms (Bubble Timeline)"""
    # Select key terms
    # 1. Most significant
    top_significant = df.nlargest(3, 'Total norm count')['Title term'].tolist()
    # 2. Most stable
    top_stable = df[~df['Title term'].isin(top_significant)].nlargest(2, 'Stability')['Title term'].tolist()
    # 3. Most variable
    top_changing = df[~df['Title term'].isin(top_significant + top_stable)].nsmallest(2, 'Stability')['Title term'].tolist()
    # 4. High transfer index
    top_transfer = df[~df['Title term'].isin(top_significant + top_stable + top_changing)].nlargest(2, 'Transfer Index')['Title term'].tolist()
    
    selected_terms = top_significant + top_stable + top_changing + top_transfer
    df_selected = df[df['Title term'].isin(selected_terms)]
    
    if len(df_selected) == 0:
        return None
    
    # Create data for timeline
    timeline_data = []
    stages = ['Reference', 'Analyzed', 'Citing']
    stage_cols = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
    
    for _, row in df_selected.iterrows():
        for stage, col in zip(stages, stage_cols):
            timeline_data.append({
                'Term': row['Title term'],
                'Stage': stage,
                'Frequency': row[col],
                'Type': row['Type'],
                'Maturity': row['Maturity Index'],
                'Stability': row['Stability']
            })
    
    df_timeline = pd.DataFrame(timeline_data)
    
    # Create absolute values for size
    df_timeline['Maturity_Abs'] = df_timeline['Maturity'].abs()
    if df_timeline['Maturity_Abs'].max() > 0:
        # Scale to 1-40 for better visualization
        min_size = df_timeline['Maturity_Abs'].min()
        max_size = df_timeline['Maturity_Abs'].max()
        df_timeline['Maturity_Size'] = 1 + 39 * (df_timeline['Maturity_Abs'] - min_size) / (max_size - min_size)
    else:
        df_timeline['Maturity_Size'] = 20  # default value
    
    fig = px.scatter(
        df_timeline,
        x='Stage',
        y='Frequency',
        size='Maturity_Size',
        color='Term',
        symbol='Type',
        hover_name='Term',
        hover_data={'Stability': ':.2f', 'Maturity': ':.2f'},
        size_max=settings['bubble_size_max'],
        color_discrete_sequence=COLOR_PALETTES[settings['color_palette']],
        title='<b>10. Maturity Dynamics of Key Terms</b><br><i>Bubble size: |Maturity Index|, Shape: Term type</i>',
        labels={
            'Stage': 'Scientific stage',
            'Frequency': 'Normalized frequency',
            'Term': 'Term',
            'Type': 'Type'
        }
    )
    
    # Add lines connecting points for each term
    for term in selected_terms:
        term_data = df_timeline[df_timeline['Term'] == term].sort_values('Stage')
        fig.add_trace(
            go.Scatter(
                x=term_data['Stage'],
                y=term_data['Frequency'],
                mode='lines',
                line=dict(width=1, color='gray'),
                showlegend=False,
                hoverinfo='skip'
            )
        )
    
    # Apply scientific style
    fig = apply_scientific_style(fig, settings)
    
    fig.update_layout(
        height=500 + len(selected_terms) * 10,  # Dynamic height
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
            font=dict(size=settings['font_size_legend'] - 2)
        )
    )
    
    return fig

def optimize_figure_for_export(fig, graph_num):
    """Optimize figure settings for PNG export"""
    import numpy as np
    
    if fig is None:
        return fig
        
    # Remove complex elements that might cause export issues
    if hasattr(fig, 'layout'):
        # Simplify complex annotations
        if hasattr(fig.layout, 'annotations') and fig.layout.annotations:
            if len(fig.layout.annotations) > 10:
                # Keep only first 5 annotations for export
                fig.layout.annotations = fig.layout.annotations[:5]
        
        # Reduce data points for scatter plots
        if graph_num in [1, 5, 10]:  # Scatter plots
            for trace in fig.data:
                if hasattr(trace, 'mode') and trace.mode and 'markers' in trace.mode:
                    # Limit to 500 points maximum for better export
                    if hasattr(trace, 'x') and trace.x is not None and len(trace.x) > 500:
                        try:
                            indices = np.linspace(0, len(trace.x)-1, 500, dtype=int)
                            trace.x = [trace.x[i] for i in indices]
                            trace.y = [trace.y[i] for i in indices]
                            if hasattr(trace, 'text') and trace.text is not None:
                                trace.text = [trace.text[i] for i in indices] if len(trace.text) > 0 else None
                        except:
                            pass  # If sampling fails, keep original
    
    return fig
    
def create_zip_file(figures, df, settings):
    """Create ZIP file with all graphs"""
    import warnings
    warnings.filterwarnings('ignore')
    
    zip_buffer = io.BytesIO()
    
    successful_exports = 0
    fallback_exports = 0
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for i, current_fig in enumerate(figures, 1):
            if current_fig is not None:
                try:
                    # Проверяем, является ли фигура Plotly Figure
                    if hasattr(current_fig, 'to_image'):
                        # Устанавливаем размеры фигуры
                        current_fig.update_layout(
                            width=1200,
                            height=800,
                            paper_bgcolor='white',
                            plot_bgcolor='white'
                        )
                        
                        # Пробуем сохранить как PNG
                        try:
                            # Попытка 1: с использованием kaleido (рекомендуется)
                            try:
                                # Проверяем доступность kaleido
                                import kaleido
                                img_bytes = current_fig.to_image(
                                    format="png", 
                                    width=1200, 
                                    height=800,
                                    scale=1,
                                    engine="kaleido"
                                )
                            except (ImportError, Exception) as e:
                                # Попытка 2: без указания движка (автовыбор)
                                img_bytes = current_fig.to_image(
                                    format="png", 
                                    width=1200, 
                                    height=800,
                                    scale=1
                                )
                            
                            # Проверяем, что получили валидные данные PNG
                            if img_bytes and len(img_bytes) > 100:
                                filename = f"graph_{i:02d}.png"
                                zip_file.writestr(filename, img_bytes)
                                successful_exports += 1
                            else:
                                raise ValueError("PNG data is empty or too small")
                                
                        except Exception as e:
                            # Пробуем меньшие размеры
                            try:
                                img_bytes = current_fig.to_image(
                                    format="png", 
                                    width=800, 
                                    height=600,
                                    scale=1
                                )
                                
                                if img_bytes and len(img_bytes) > 100:
                                    filename = f"graph_{i:02d}.png"
                                    zip_file.writestr(filename, img_bytes)
                                    successful_exports += 1
                                else:
                                    raise ValueError("PNG data is empty even with smaller size")
                                    
                            except Exception as e2:
                                raise Exception(f"PNG export failed: {str(e2)[:100]}")
                    
                    else:
                        raise ValueError("Figure object doesn't have to_image method")
                        
                except Exception as e:
                    # Fallback: save as HTML с информацией об ошибке
                    try:
                        st.warning(f"⚠️ Graph {i} saved as HTML: {str(e)[:100]}")
                        
                        html_content = f"""
                        <!DOCTYPE html>
                        <html>
                        <head>
                            <title>Graph {i}</title>
                            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
                            <style>
                                body {{ margin: 20px; background: white; }}
                                .info {{ 
                                    background: #fff3cd; 
                                    border: 1px solid #ffeaa7; 
                                    padding: 10px; 
                                    margin: 10px 0; 
                                    border-radius: 5px;
                                }}
                                .error {{ color: #e74c3c; font-weight: bold; }}
                            </style>
                        </head>
                        <body>
                            <div class="info">
                                <strong>Note:</strong> This graph was saved as HTML because PNG export failed.
                                <div class="error">Error: {str(e)[:200]}</div>
                                <div>To export as PNG, install: <code>pip install -U kaleido</code></div>
                            </div>
                            <div style="width: 100%; height: 85vh;">
                                {current_fig.to_html(full_html=False, include_plotlyjs=False)}
                            </div>
                        </body>
                        </html>
                        """
                        
                        img_bytes = html_content.encode('utf-8')
                        filename = f"graph_{i:02d}.html"
                        fallback_exports += 1
                        
                        zip_file.writestr(filename, img_bytes)
                        
                    except Exception as inner_e:
                        # Ultimate fallback: save as error text
                        error_text = f"""
                        ERROR EXPORTING GRAPH {i}
                        ========================
                        PNG Error: {str(e)[:200]}
                        HTML Error: {str(inner_e)[:200]}
                        
                        Data points: {len(current_fig.data) if hasattr(current_fig, 'data') else 'N/A'}
                        """
                        img_bytes = error_text.encode('utf-8')
                        filename = f"graph_{i:02d}_ERROR.txt"
                        zip_file.writestr(filename, img_bytes)
        
        # Save settings
        settings_text = "SETTINGS USED FOR ANALYSIS:\n"
        for key, value in settings.items():
            settings_text += f"{key}: {value}\n"
        
        zip_file.writestr("settings.txt", settings_text)
        
        # Save data summary with export statistics
        summary = f"""SCIENTIFIC TERMS EVOLUTION ANALYSIS
Generation date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total terms analyzed: {len(df)}
Graphs generated: {len([f for f in figures if f is not None])}
Successfully exported as PNG: {successful_exports}
Exported as HTML (fallback): {fallback_exports}

EXPORT NOTES:
{'⚠️ Some graphs exported as HTML due to PNG export limitations' if fallback_exports > 0 else '✓ All graphs exported as PNG'}
{'For better PNG export, ensure kaleido is installed: pip install -U kaleido' if fallback_exports > 0 else ''}

DATA SUMMARY:
- Average stability: {df['Stability'].mean():.3f}
- Average transfer index: {df[df['Reference norm count'] > 0]['Transfer Index'].median():.3f}
- Number of term types: {len(df['Type'].unique())}
- Range of total significance: {df['Total norm count'].min():.4f} - {df['Total norm count'].max():.4f}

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

PNG EXPORT REQUIREMENTS:
1. Install kaleido for reliable PNG export: pip install -U kaleido
2. For Streamlit Cloud, add kaleido to requirements.txt
3. If PNG fails, HTML files are provided as fallback

RECOMMENDATIONS FOR SCIENTIFIC PUBLICATION:
- Graphs 1, 4, 5 are most informative for discussion
- Graph 9 shows fundamental linguistic properties
- Use graphs 3 and 10 to illustrate dynamics
- Consider using colorblind-friendly palettes for accessibility"""
        
        zip_file.writestr("README.txt", summary)
        
        # Also save a simplified CSV of the data
        df_simple = df.copy()
        essential_cols = ['Title term', 'Type', 'Analyzed norm count', 
                         'Reference norm count', 'Citing norm Count', 
                         'Total norm count', 'Transfer Index', 'Stability']
        available_cols = [col for col in essential_cols if col in df_simple.columns]
        df_simple = df_simple[available_cols]
        csv_data = df_simple.to_csv(index=False)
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
            'font_size_title': 16,
            'font_size_labels': 14,
            'font_size_axes': 12,
            'font_size_ticks': 10,
            'font_size_legend': 11,
            'font_size_heatmap_text': 9,
            'font_size_heatmap_y': 8,
            'bubble_size_max': 40,
            'color_palette': 'Scientific (default)',
            'heatmap_colorscale': 'Viridis',
            'zipf_colorscale': 'Viridis',
            'show_labels': True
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
            "Title font size", 10, 24, 16, 1
        )
        st.session_state['settings']['font_size_labels'] = st.slider(
            "Labels font size", 8, 20, 14, 1
        )
        st.session_state['settings']['font_size_axes'] = st.slider(
            "Axes font size", 8, 20, 12, 1
        )
        st.session_state['settings']['font_size_ticks'] = st.slider(
            "Tick font size", 6, 16, 10, 1
        )
        st.session_state['settings']['font_size_legend'] = st.slider(
            "Legend font size", 8, 20, 11, 1
        )
        st.session_state['settings']['font_size_heatmap_text'] = st.slider(
            "Heatmap text size", 6, 14, 9, 1
        )
        st.session_state['settings']['font_size_heatmap_y'] = st.slider(
            "Heatmap Y-axis font size", 6, 14, 8, 1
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
            ['Viridis', 'Plasma', 'Inferno', 'Magma', 'Cividis', 'Hot', 'Blues', 'Greens', 'Reds', 'Greys'],
            index=0
        )
        
        st.session_state['settings']['zipf_colorscale'] = st.selectbox(
            "Zipf plot colorscale",
            ['Viridis', 'Plasma', 'Inferno', 'Magma', 'Cividis', 'Rainbow', 'Jet'],
            index=0
        )
        
        st.session_state['settings']['show_labels'] = st.checkbox(
            "Show term labels on scatter plots", value=True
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
        
        **Metrics:**
        - **Transfer Index:** Citing/Reference
        - **Externality score:** Reference+Citing - Analyzed
        - **Stability:** 1 - σ/μ (across three frequency types)
        - **Maturity Index:** Stability × |Transfer Index|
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
        """)
        
        st.markdown(f"*Version 2.0 • {datetime.now().year}*")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📋 Data Input")
        st.markdown("""
        **Data format:** TSV (tab-separated values)
        
        **Columns:** Title term, Variants, Type, Analyzed count, Reference count, Citing Count, 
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
                            st.metric("Term types", len(df['Type'].unique()))
                        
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
                    st.download_button(
                        label="⬇️ Download ZIP archive",
                        data=zip_buffer,
                        file_name=f"scientific_terms_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                        mime="application/zip",
                        use_container_width=True
                    )
    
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
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.warning("Could not create graph 1")
        
        with tab2:
            fig2 = plot_2_transfer_index(df, settings)
            if fig2:
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("Could not create graph 2 (no data for transfer index)")
        
        with tab3:
            fig3 = plot_3_term_evolution(df, settings)
            if fig3:
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.warning("Could not create graph 3")
        
        with tab4:
            fig4 = plot_4_externality_score(df, settings)
            if fig4:
                st.plotly_chart(fig4, use_container_width=True)
            else:
                st.warning("Could not create graph 4")
        
        with tab5:
            fig5 = plot_5_stability_vs_significance(df, settings)
            if fig5:
                st.plotly_chart(fig5, use_container_width=True)
            else:
                st.warning("Could not create graph 5")
        
        with tab6:
            fig6 = plot_6_clustered_heatmap(df, settings)
            if fig6:
                st.plotly_chart(fig6, use_container_width=True)
            else:
                st.warning("Could not create graph 6")
        
        with tab7:
            fig7 = plot_7_type_distribution(df, settings)
            if fig7:
                st.plotly_chart(fig7, use_container_width=True)
            else:
                st.warning("Could not create graph 7")
        
        with tab8:
            fig8 = plot_8_variability_analysis(df, settings)
            if fig8:
                st.plotly_chart(fig8, use_container_width=True)
            else:
                st.warning("Could not create graph 8")
        
        with tab9:
            fig9 = plot_9_zipf_law(df, settings)
            if fig9:
                st.plotly_chart(fig9, use_container_width=True)
            else:
                st.warning("Could not create graph 9")
        
        with tab10:
            fig10 = plot_10_maturity_timeline(df, settings)
            if fig10:
                st.plotly_chart(fig10, use_container_width=True)
            else:
                st.warning("Could not create graph 10")

# Запуск приложения
if __name__ == "__main__":
    main()







