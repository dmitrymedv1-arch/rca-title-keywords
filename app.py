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

# Настройка Plotly для научной графики
pio.templates.default = "plotly_white"
scientific_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                     '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

# Конфигурация страницы Streamlit
st.set_page_config(
    page_title="Анализ эволюции научных терминов",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== ФУНКЦИИ ДЛЯ АНАЛИЗА ==========
def create_dataframe_from_text(text):
    """Создаем DataFrame из введенного текста"""
    try:
        # Разделяем строки
        lines = text.strip().split('\n')
        
        # Обрабатываем каждую строку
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
            # Добавляем дополнительные метрики
            df = calculate_additional_metrics(df)
            return df
        else:
            return None
    
    except Exception as e:
        st.error(f"Ошибка при обработке данных: {e}")
        return None

def calculate_additional_metrics(df):
    """Вычисляем дополнительные метрики для анализа"""
    # Индекс трансляции (Citing/Reference)
    epsilon = 0.001  # для избежания деления на ноль
    df['Transfer Index'] = df['Citing norm Count'] / (df['Reference norm count'] + epsilon)
    
    # Внешний vs внутренний язык
    df['Externality Score'] = (df['Reference norm count'] + df['Citing norm Count']) - df['Analyzed norm count']
    
    # Стабильность термина
    norms = df[['Analyzed norm count', 'Reference norm count', 'Citing norm Count']].values
    df['Stability'] = 1 - (np.std(norms, axis=1) / (np.mean(norms, axis=1) + epsilon))
    
    # Индекс зрелости
    df['Maturity Index'] = df['Stability'] * df['Transfer Index'].abs()
    
    # Количество вариантов
    df['Variant Count'] = df['Variants'].apply(lambda x: len(str(x).split(', ')) if pd.notna(x) else 1)
    
    return df

# ========== ФУНКЦИИ ДЛЯ ПОСТРОЕНИЯ ГРАФИКОВ ==========
def plot_1_science_influence_map(df):
    """1. Карта научного влияния (Bubble Scatter Plot)"""
    # Выбираем топ-N терминов для лучшей читаемости
    n_terms = min(100, len(df))
    df_top = df.nlargest(n_terms, 'Total norm count')
    
    # Создаем абсолютные значения для размера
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
        size_max=40,
        title='<b>1. Карта научного влияния терминов</b><br><i>Размер: Частота в анализируемой работе, Цвет: Тип термина</i>',
        labels={
            'Reference norm count': 'Нормализованная частота в ссылках',
            'Citing norm Count': 'Нормализованная частота в цитированиях',
            'Type': 'Тип термина'
        }
    )
    
    # Добавляем квадранты
    x_median = df_top['Reference norm count'].median()
    y_median = df_top['Citing norm Count'].median()
    
    fig.add_hline(y=y_median, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=x_median, line_dash="dash", line_color="gray", opacity=0.5)
    
    # Аннотации для квадрантов
    fig.add_annotation(x=0.05, y=0.95, xref="paper", yref="paper",
                       text="Эмерджентные", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.95, xref="paper", yref="paper",
                       text="Ключевые", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.05, y=0.05, xref="paper", yref="paper",
                       text="Нишевые", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.05, xref="paper", yref="paper",
                       text="Фундамент", showarrow=False, font=dict(size=10))
    
    fig.update_layout(
        width=1000,
        height=700,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

def plot_2_transfer_index(df):
    """2. Индекс трансляции термина (Bar Chart)"""
    # Топ-30 по Transfer Index
    df_top = df[df['Reference norm count'] > 0].nlargest(30, 'Transfer Index')
    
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
        title='<b>2. Индекс трансляции терминов</b><br><i>Сравнение частоты в цитирующих работах относительно ссылок</i>',
        labels={
            'Transfer Index': 'Индекс трансляции (Citing/Reference)',
            'Title term': 'Термин'
        }
    )
    
    # Добавляем вертикальную линию на 1 (равное влияние)
    fig.add_vline(x=1, line_dash="dash", line_color="red", opacity=0.7,
                  annotation_text="Баланс", annotation_position="top right")
    
    fig.update_layout(
        width=1000,
        height=800,
        yaxis={'categoryorder': 'total ascending'},
        showlegend=True
    )
    
    return fig

def plot_3_term_evolution(df):
    """3. Динамика топ-10 терминов (Multi-line Chart)"""
    # Топ-10 по Total norm count
    top_terms = df.nlargest(10, 'Total norm count')['Title term'].tolist()
    df_top = df[df['Title term'].isin(top_terms)]
    
    # Подготовка данных для линейного графика
    evolution_data = []
    for _, row in df_top.iterrows():
        evolution_data.extend([
            {'Term': row['Title term'], 'Stage': 'Reference', 'Value': row['Reference norm count'], 'Type': row['Type']},
            {'Term': row['Title term'], 'Stage': 'Analyzed', 'Value': row['Analyzed norm count'], 'Type': row['Type']},
            {'Term': row['Title term'], 'Stage': 'Citing', 'Value': row['Citing norm Count'], 'Type': row['Type']}
        ])
    
    df_evol = pd.DataFrame(evolution_data)
    
    # Порядок стадий
    stage_order = ['Reference', 'Analyzed', 'Citing']
    df_evol['Stage'] = pd.Categorical(df_evol['Stage'], categories=stage_order, ordered=True)
    
    fig = px.line(
        df_evol,
        x='Stage',
        y='Value',
        color='Term',
        line_dash='Type',
        markers=True,
        title='<b>3. Эволюция топ-10 терминов</b><br><i>Динамика нормализованной частоты</i>',
        labels={
            'Value': 'Нормализованная частота',
            'Stage': 'Научный этап'
        }
    )
    
    fig.update_layout(
        width=1000,
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            font=dict(size=9)
        )
    )
    
    return fig

def plot_4_externality_score(df):
    """4. Контраст "внутренний vs внешний язык" (Diverging Bar Chart)"""
    # Сортируем по абсолютному значению Externality Score
    df['Abs Score'] = df['Externality Score'].abs()
    df_top = df.nlargest(30, 'Abs Score')
    
    # Определяем цвет в зависимости от знака
    df_top['Color Group'] = df_top['Externality Score'].apply(
        lambda x: 'Внешний язык (поле)' if x >= 0 else 'Внутренний язык (авторы)'
    )
    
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
        color_discrete_map={
            'Внешний язык (поле)': '#2ca02c',
            'Внутренний язык (авторы)': '#d62728'
        },
        title='<b>4. Контраст: внешний vs внутренний язык</b><br><i>Положительные значения: термины поля, Отрицательные: авторские термины</i>',
        labels={
            'Externality Score': 'Внешность термина (Reference+Citing - Analyzed)',
            'Title term': 'Термин',
            'Color Group': 'Группа'
        }
    )
    
    # Добавляем вертикальную линию на 0
    fig.add_vline(x=0, line_dash="dash", line_color="black", opacity=0.7)
    
    fig.update_layout(
        width=1000,
        height=800,
        yaxis={'categoryorder': 'total ascending'},
        showlegend=True
    )
    
    return fig

def plot_5_stability_vs_significance(df):
    """5. Стабильность vs значимость (Scatter Plot)"""
    # Фильтруем только значимые термины
    df_filtered = df[df['Total norm count'] > 0.01]
    
    if len(df_filtered) == 0:
        return None
    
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
        size_max=40,
        title='<b>5. Стабильность vs значимость терминов</b><br><i>Размер: Индекс трансляции</i>',
        labels={
            'Total norm count': 'Общая значимость',
            'Stability': 'Стабильность (1 - σ/μ)',
            'Type': 'Тип термина'
        }
    )
    
    # Добавляем квадрантные линии
    x_median = df_filtered['Total norm count'].median()
    y_median = df_filtered['Stability'].median()
    
    fig.add_hline(y=y_median, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=x_median, line_dash="dash", line_color="gray", opacity=0.5)
    
    # Аннотации для квадрантов
    fig.add_annotation(x=0.05, y=0.95, xref="paper", yref="paper",
                       text="Стабильное ядро", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.95, xref="paper", yref="paper",
                       text="Значимые\nинновации", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.05, y=0.05, xref="paper", yref="paper",
                       text="Нестабильные\nнишевые", showarrow=False, font=dict(size=10))
    fig.add_annotation(x=0.95, y=0.05, xref="paper", yref="paper",
                       text="Значимые\nфлуктуации", showarrow=False, font=dict(size=10))
    
    fig.update_layout(
        width=1000,
        height=700,
        showlegend=True
    )
    
    return fig

def plot_6_clustered_heatmap(df):
    """6. Тепловая карта с кластеризацией (Heatmap)"""
    # Топ-50 терминов
    n_terms = min(50, len(df))
    df_top = df.nlargest(n_terms, 'Total norm count')
    
    # Создаем матрицу для heatmap
    terms = df_top['Title term'].tolist()
    metrics = ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']
    
    # Нормализуем каждую колонку отдельно для лучшей визуализации
    matrix = []
    for metric in metrics:
        values = df_top[metric].values
        # Масштабируем к 0-1
        if values.max() > 0:
            scaled = (values - values.min()) / (values.max() - values.min())
        else:
            scaled = values
        matrix.append(scaled)
    
    matrix = np.array(matrix).T  # Транспонируем для правильной ориентации
    
    fig = go.Figure(data=go.Heatmap(
      z=matrix,
      x=['Ссылки', 'Анализ', 'Цитирование'],
      y=terms,
      colorscale='Viridis',
      hoverongaps=False,
      colorbar=dict(
          title=dict(
              text="Нормализованная<br>частота",
              side="right"
          )
      ),
      text=np.round(matrix, 3),
      texttemplate='%{text}',
      textfont={"size": 10}
  ))
    
    fig.update_layout(
        title='<b>6. Тепловая карта частот терминов</b><br><i>Топ-50 терминов по общей значимости</i>',
        width=800,
        height=1200,
        yaxis=dict(tickfont=dict(size=9)),
        xaxis=dict(tickfont=dict(size=11))
    )
    
    return fig

def plot_7_type_distribution(df):
    """7. Распределение типов терминов (Stacked Bar + Radar)"""
    # Создаем subplot
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('<b>Распределение по типам</b>', '<b>Средние значения по типам</b>'),
        specs=[[{"type": "bar"}, {"type": "polar"}]]
    )
    
    # График 1: Stacked Bar
    type_by_stage = df.groupby('Type').agg({
        'Reference norm count': 'sum',
        'Analyzed norm count': 'sum',
        'Citing norm Count': 'sum'
    }).reset_index()
    
    # Нормализуем суммы
    for col in ['Reference norm count', 'Analyzed norm count', 'Citing norm Count']:
        total = type_by_stage[col].sum()
        if total > 0:
            type_by_stage[col] = type_by_stage[col] / total
    
    for i, col in enumerate(['Reference norm count', 'Analyzed norm count', 'Citing norm Count']):
        fig.add_trace(
            go.Bar(
                name=col.replace(' norm count', '').replace(' Count', ''),
                x=type_by_stage['Type'],
                y=type_by_stage[col],
                marker_color=scientific_colors[i],
                text=[f'{v:.1%}' for v in type_by_stage[col]],
                textposition='auto'
            ),
            row=1, col=1
        )
    
    # График 2: Radar chart
    radar_categories = ['Reference', 'Analyzed', 'Citing']
    
    for type_name in df['Type'].unique():
        type_data = df[df['Type'] == type_name]
        
        # Вычисляем средние значения
        r_values = [
            type_data['Reference norm count'].mean(),
            type_data['Analyzed norm count'].mean(),
            type_data['Citing norm Count'].mean()
        ]
        
        # Замыкаем круг
        r_values = r_values + [r_values[0]]
        
        fig.add_trace(
            go.Scatterpolar(
                name=type_name,
                r=r_values,
                theta=radar_categories + [radar_categories[0]],
                fill='toself',
                line=dict(width=2)
            ),
            row=1, col=2
        )
    
    fig.update_layout(
        title='<b>7. Распределение типов терминов</b>',
        width=1200,
        height=500,
        barmode='stack',
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max(df['Reference norm count'].max(), 
                             df['Analyzed norm count'].max(),
                             df['Citing norm Count'].max())]
            )
        ),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02
        )
    )
    
    return fig

def plot_8_variability_analysis(df):
    """8. Вариативность терминов (Grouped Bar Chart)"""
    # Топ-15 терминов по количеству вариантов
    df_top = df.nlargest(15, 'Variant Count')
    
    # Подготавливаем данные для группированного bar chart
    variability_data = []
    for _, row in df_top.iterrows():
        variants = str(row['Variants']).split(', ')
        main_term = row['Title term']
        
        for i, variant in enumerate(variants[:5]):  # Ограничиваем 5 вариантами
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
        title='<b>8. Вариативность терминов</b><br><i>Топ-15 терминов по количеству вариантов</i>',
        labels={
            'Term': 'Основной термин',
            'Variant Index': 'Количество вариантов',
            'Variant': 'Вариант написания'
        },
        category_orders={'Term': df_top['Title term'].tolist()}
    )
    
    fig.update_layout(
        width=1000,
        height=600,
        xaxis_tickangle=-45,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
            font=dict(size=9)
        )
    )
    
    return fig

def plot_9_zipf_law(df):
    """9. Закон Ципфа для научной лексики (Log-Log Plot)"""
    # Сортируем по Total norm count
    df_sorted = df.sort_values('Total norm count', ascending=False).reset_index(drop=True)
    df_sorted['Rank'] = df_sorted.index + 1
    
    # Теоретическая кривая Ципфа
    max_freq = df_sorted['Total norm count'].iloc[0]
    zipf_freq = [max_freq / (i + 1) for i in range(len(df_sorted))]
    
    fig = go.Figure()
    
    # Фактические данные
    fig.add_trace(go.Scatter(
        x=df_sorted['Rank'],
        y=df_sorted['Total norm count'],
        mode='markers',
        name='Фактические данные',
        marker=dict(
            size=6,
            color=df_sorted.index,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Порядковый<br>номер")
        ),
        text=df_sorted['Title term'],
        hoverinfo='text+x+y'
    ))
    
    # Теоретическая кривая
    fig.add_trace(go.Scatter(
        x=df_sorted['Rank'],
        y=zipf_freq,
        mode='lines',
        name='Закон Ципфа (теоретический)',
        line=dict(color='red', dash='dash')
    ))
    
    # Определяем границы
    total_terms = len(df_sorted)
    core_boundary = min(20, total_terms // 10)
    main_boundary = min(200, total_terms // 2)
    
    # Добавляем аннотации для областей
    fig.add_vrect(
        x0=0, x1=core_boundary,
        fillcolor="green", opacity=0.1,
        layer="below", line_width=0,
        annotation_text=f"Ядро области<br>(первые {core_boundary} терминов)",
        annotation_position="top left"
    )
    
    fig.add_vrect(
        x0=core_boundary, x1=main_boundary,
        fillcolor="yellow", opacity=0.1,
        layer="below", line_width=0,
        annotation_text=f"Основной словарь<br>(следующие {main_boundary-core_boundary})",
        annotation_position="top left"
    )
    
    fig.add_vrect(
        x0=main_boundary, x1=total_terms,
        fillcolor="lightblue", opacity=0.1,
        layer="below", line_width=0,
        annotation_text=f"Длинный хвост<br>(остальные {total_terms-main_boundary})",
        annotation_position="top left"
    )
    
    fig.update_layout(
        title='<b>9. Распределение Ципфа для научной лексики</b><br><i>Логарифмические шкалы</i>',
        width=1000,
        height=700,
        xaxis_type="log",
        yaxis_type="log",
        xaxis_title="Ранг термина (log)",
        yaxis_title="Нормализованная частота (log)",
        showlegend=True
    )
    
    return fig

def plot_10_maturity_timeline(df):
    """10. Индекс научной зрелости термина (Bubble Timeline)"""
    # Выбираем несколько ключевых терминов
    # 1. Самые значимые
    top_significant = df.nlargest(3, 'Total norm count')['Title term'].tolist()
    # 2. Самые стабильные
    top_stable = df[~df['Title term'].isin(top_significant)].nlargest(2, 'Stability')['Title term'].tolist()
    # 3. Самые изменчивые
    top_changing = df[~df['Title term'].isin(top_significant + top_stable)].nsmallest(2, 'Stability')['Title term'].tolist()
    # 4. Высокий индекс трансляции
    top_transfer = df[~df['Title term'].isin(top_significant + top_stable + top_changing)].nlargest(2, 'Transfer Index')['Title term'].tolist()
    
    selected_terms = top_significant + top_stable + top_changing + top_transfer
    df_selected = df[df['Title term'].isin(selected_terms)]
    
    if len(df_selected) == 0:
        return None
    
    # Создаем данные для timeline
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
    
    # Создаем абсолютные значения для размера
    df_timeline['Maturity_Abs'] = df_timeline['Maturity'].abs()
    if df_timeline['Maturity_Abs'].max() > 0:
        # Масштабируем к 1-40 для лучшей визуализации
        min_size = df_timeline['Maturity_Abs'].min()
        max_size = df_timeline['Maturity_Abs'].max()
        df_timeline['Maturity_Size'] = 1 + 39 * (df_timeline['Maturity_Abs'] - min_size) / (max_size - min_size)
    else:
        df_timeline['Maturity_Size'] = 20  # значение по умолчанию
    
    fig = px.scatter(
        df_timeline,
        x='Stage',
        y='Frequency',
        size='Maturity_Size',
        color='Term',
        symbol='Type',
        hover_name='Term',
        hover_data={'Stability': ':.2f', 'Maturity': ':.2f'},
        size_max=40,
        title='<b>10. Динамика зрелости ключевых терминов</b><br><i>Размер: |Индекс зрелости|, Форма: Тип термина</i>',
        labels={
            'Stage': 'Научный этап',
            'Frequency': 'Нормализованная частота',
            'Term': 'Термин',
            'Type': 'Тип'
        }
    )
    
    # Добавляем линии, соединяющие точки для каждого термина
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
    
    fig.update_layout(
        width=1000,
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
            font=dict(size=9)
        )
    )
    
    return fig

def create_zip_file(figures):
    """Создает ZIP-файл со всеми графиками"""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for i, fig in enumerate(figures, 1):
            if fig is not None:
                # Сохраняем каждый график
                img_bytes = fig.to_image(format="png", width=1200, height=800, scale=2)
                
                # Создаем имя файла
                filename = f"graph_{i:02d}.png"
                
                # Добавляем в ZIP
                zip_file.writestr(filename, img_bytes)
        
        # Также сохраняем сводную информацию
        info_text = f"""АНАЛИЗ ЭВОЛЮЦИИ НАУЧНЫХ ТЕРМИНОВ
Дата генерации: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Всего графиков: {len([f for f in figures if f is not None])}

Список графиков:
1. Карта научного влияния терминов
2. Индекс трансляции терминов
3. Эволюция топ-10 терминов
4. Контраст: внешний vs внутренний язык
5. Стабильность vs значимость терминов
6. Тепловая карта частот терминов
7. Распределение типов терминов
8. Вариативность терминов
9. Закон Ципфа для научной лексики
10. Динамика зрелости ключевых терминов

Рекомендации для научной публикации:
- Графики 1, 4, 5 наиболее информативны для обсуждения
- График 9 показывает фундаментальные лингвистические свойства
- Используйте графики 3 и 10 для иллюстрации динамики"""
        
        zip_file.writestr("README.txt", info_text)
    
    zip_buffer.seek(0)
    return zip_buffer

# ========== ОСНОВНОЙ ИНТЕРФЕЙС STREAMLIT ==========
def main():
    # Заголовок приложения
    st.title("📊 Анализ эволюции научных терминов")
    st.markdown("---")
    
    # Создаем две колонки для интерфейса
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📋 Ввод данных")
        st.markdown("""
        **Формат данных:** TSV (табуляция между столбцами)
        
        **Столбцы:** Title term, Variants, Type, Analyzed count, Reference count, Citing Count, 
        Analyzed norm count, Reference norm count, Citing norm Count, Total norm count
        
        **Пример строки:**
        ```
        cell\tcell, cells\tcontent\t6\t1486\t205\t0.6\t0.3897\t0.2625\t0.7722
        ```
        """)
        
        # Текстовое поле для ввода данных
        data_text = st.text_area(
            "Вставьте данные:",
            height=200,
            placeholder="cell\tcell, cells\tcontent\t6\t1486\t205\t0.6\t0.3897\t0.2625\t0.7722\noxide\toxidation, oxide\tcontent\t6\t1604\t194\t0.6\t0.4207\t0.2484\t0.7891\nhydrogen\thydrocarbon, hydrogen, hydrothermal, hydroxide, hydroxides\tcontent\t1\t343\t180\t0.1\t0.09\t0.2305\t0.3405",
            help="Вставьте данные в формате TSV. Каждая строка - отдельный термин."
        )
    
    with col2:
        st.markdown("### ⚙️ Управление")
        
        # Кнопка для обработки данных
        if st.button("📈 ОБРАБОТАТЬ ДАННЫЕ И ПОСТРОИТЬ ГРАФИКИ", 
                    type="primary", 
                    use_container_width=True):
            
            if not data_text.strip():
                st.error("❌ Пожалуйста, введите данные для анализа.")
            else:
                with st.spinner("🔍 Обработка данных..."):
                    # Обрабатываем данные
                    df = create_dataframe_from_text(data_text)
                    
                    if df is not None:
                        # Сохраняем данные в сессии
                        st.session_state['df'] = df
                        st.session_state['data_processed'] = True
                        
                        # Показываем статистику
                        st.success(f"✅ Успешно загружено {len(df)} терминов")
                        
                        # Отображаем статистику
                        st.markdown("### 📊 Статистика данных")
                        col_stat1, col_stat2, col_stat3 = st.columns(3)
                        
                        with col_stat1:
                            st.metric("Всего терминов", len(df))
                            st.metric("Типы терминов", len(df['Type'].unique()))
                        
                        with col_stat2:
                            st.metric("Средняя стабильность", f"{df['Stability'].mean():.3f}")
                            st.metric("Макс. значимость", f"{df['Total norm count'].max():.3f}")
                        
                        with col_stat3:
                            trans_idx = df[df['Reference norm count'] > 0]['Transfer Index'].median()
                            st.metric("Средний индекс трансляции", f"{trans_idx:.3f}")
                            st.metric("Диапазон значимости", 
                                     f"{df['Total norm count'].min():.4f} - {df['Total norm count'].max():.4f}")
                        
                        # Показываем таблицу данных
                        with st.expander("📋 Просмотр данных", expanded=False):
                            st.dataframe(df, use_container_width=True)
        
        st.markdown("---")
        
        # Кнопка для скачивания всех графиков
        if 'data_processed' in st.session_state and st.session_state['data_processed']:
            if st.button("📥 СКАЧАТЬ ВСЕ ГРАФИКИ (ZIP)", 
                        use_container_width=True,
                        type="secondary"):
                
                with st.spinner("🗜️ Создание ZIP-архива..."):
                    # Строим все графики
                    figures = []
                    df = st.session_state['df']
                    
                    figures.append(plot_1_science_influence_map(df))
                    figures.append(plot_2_transfer_index(df))
                    figures.append(plot_3_term_evolution(df))
                    figures.append(plot_4_externality_score(df))
                    figures.append(plot_5_stability_vs_significance(df))
                    figures.append(plot_6_clustered_heatmap(df))
                    figures.append(plot_7_type_distribution(df))
                    figures.append(plot_8_variability_analysis(df))
                    figures.append(plot_9_zipf_law(df))
                    figures.append(plot_10_maturity_timeline(df))
                    
                    # Создаем ZIP-архив
                    zip_buffer = create_zip_file(figures)
                    
                    # Создаем кнопку для скачивания
                    st.download_button(
                        label="⬇️ Скачать ZIP-архив",
                        data=zip_buffer,
                        file_name=f"science_term_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                        mime="application/zip",
                        use_container_width=True
                    )
    
    # Разделитель
    st.markdown("---")
    
    # Отображение графиков если данные обработаны
    if 'data_processed' in st.session_state and st.session_state['data_processed']:
        df = st.session_state['df']
        
        st.markdown("## 📈 Визуализация результатов")
        
        # Создаем вкладки для разных графиков
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
            "1️⃣ Карта влияния", "2️⃣ Индекс трансляции", "3️⃣ Эволюция терминов",
            "4️⃣ Внешний vs внутренний", "5️⃣ Стабильность vs значимость",
            "6️⃣ Тепловая карта", "7️⃣ Распределение типов", "8️⃣ Вариативность",
            "9️⃣ Закон Ципфа", "🔟 Динамика зрелости"
        ])
        
        with tab1:
            fig1 = plot_1_science_influence_map(df)
            if fig1:
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.warning("Не удалось построить график 1")
        
        with tab2:
            fig2 = plot_2_transfer_index(df)
            if fig2:
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.warning("Не удалось построить график 2 (нет данных для индекса трансляции)")
        
        with tab3:
            fig3 = plot_3_term_evolution(df)
            if fig3:
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.warning("Не удалось построить график 3")
        
        with tab4:
            fig4 = plot_4_externality_score(df)
            if fig4:
                st.plotly_chart(fig4, use_container_width=True)
            else:
                st.warning("Не удалось построить график 4")
        
        with tab5:
            fig5 = plot_5_stability_vs_significance(df)
            if fig5:
                st.plotly_chart(fig5, use_container_width=True)
            else:
                st.warning("Не удалось построить график 5")
        
        with tab6:
            fig6 = plot_6_clustered_heatmap(df)
            if fig6:
                st.plotly_chart(fig6, use_container_width=True)
            else:
                st.warning("Не удалось построить график 6")
        
        with tab7:
            fig7 = plot_7_type_distribution(df)
            if fig7:
                st.plotly_chart(fig7, use_container_width=True)
            else:
                st.warning("Не удалось построить график 7")
        
        with tab8:
            fig8 = plot_8_variability_analysis(df)
            if fig8:
                st.plotly_chart(fig8, use_container_width=True)
            else:
                st.warning("Не удалось построить график 8")
        
        with tab9:
            fig9 = plot_9_zipf_law(df)
            if fig9:
                st.plotly_chart(fig9, use_container_width=True)
            else:
                st.warning("Не удалось построить график 9")
        
        with tab10:
            fig10 = plot_10_maturity_timeline(df)
            if fig10:
                st.plotly_chart(fig10, use_container_width=True)
            else:
                st.warning("Не удалось построить график 10")
    
    # Боковая панель с инструкцией
    with st.sidebar:
        st.markdown("## 📌 Инструкция")
        st.markdown("""
        1. **Вставьте данные** в формате TSV в поле ввода
        2. **Нажмите кнопку** "ОБРАБОТАТЬ ДАННЫЕ И ПОСТРОИТЬ ГРАФИКИ"
        3. **Дождитесь** обработки данных и построения графиков
        4. **Используйте вкладки** для просмотра разных типов визуализаций
        5. **Скачайте все графики** в ZIP-архиве при необходимости
        
        ---
        
        **Пример данных:**
        ```
        cell\tcell, cells\tcontent\t6\t1486\t205\t0.6\t0.3897\t0.2625\t0.7722
        oxide\toxidation, oxide\tcontent\t6\t1604\t194\t0.6\t0.4207\t0.2484\t0.7891
        hydrogen\thydrocarbon, hydrogen, hydrothermal, hydroxide, hydroxides\tcontent\t1\t343\t180\t0.1\t0.09\t0.2305\t0.3405
        ```
        
        ---
        
        **Метрики:**
        - **Индекс трансляции:** Citing/Reference
        - **Внешность термина:** Reference+Citing - Analyzed
        - **Стабильность:** 1 - σ/μ (по трем типам частот)
        - **Индекс зрелости:** Стабильность × |Индекс трансляции|
        """)
        
        # Информация о приложении
        st.markdown("---")
        st.markdown("### ℹ️ О приложении")
        st.markdown("""
        Анализ эволюции научных терминов позволяет:
        - Выявлять ключевые концепции научной области
        - Анализировать динамику использования терминов
        - Оценивать влияние научных работ
        - Исследовать лингвистические паттерны
        """)
        
        st.markdown(f"*Версия 1.0 • {datetime.now().year}*")

# Запуск приложения
if __name__ == "__main__":

    main()
