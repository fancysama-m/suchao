# -*- coding: utf-8 -*-
"""
抖音评论情感分析（基础版）
保留基础情感分析和时间趋势分析
重点展示2024年后的数据趋势
"""

import pandas as pd
import jieba
import jieba.posseg as pseg
import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import seaborn as sns
from datetime import datetime
from collections import Counter
from snownlp import SnowNLP
import warnings
import shutil
from wordcloud import WordCloud
from tqdm import tqdm
import matplotlib
import matplotlib.dates as mdates

# 全局设置
warnings.filterwarnings('ignore')
plt.style.use('ggplot')
tqdm.pandas()

# ==================== 路径设置 ====================
RESULT_DIR = '基础情感分析结果'
os.makedirs(RESULT_DIR, exist_ok=True)

# 数据文件
DATA_FILE = '1舆情汇总-格式化后.xlsx'

# 特殊时间标记点
SPECIAL_DATE = '2024-05-27'


# ==================== 中文显示解决方案 ====================
def set_chinese_font():
    """确保中文能正确显示"""
    font_paths = [
        'simhei.ttf', 'msyh.ttc',
        'C:/Windows/Fonts/simhei.ttf',
        'C:/Windows/Fonts/msyh.ttc',
        '/System/Library/Fonts/STHeiti Medium.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
    ]

    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                font_prop = fm.FontProperties(fname=font_path)
                matplotlib.rcParams['font.family'] = font_prop.get_name()
                matplotlib.rcParams['axes.unicode_minus'] = False
                plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
                print(f"成功设置中文字体: {font_path}")
                return font_path
            except:
                continue

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    print("使用系统默认中文字体名称")
    return None


# 初始化中文字体
FONT_PATH = set_chinese_font()


# ==================== 数据加载 ====================
def load_data(filename=DATA_FILE):
    """加载并预处理评论数据 - 修改为读取所有工作表"""
    try:
        print(f"\n加载数据文件: {filename}")

        # 读取Excel文件中的所有工作表
        all_sheets = pd.read_excel(filename, sheet_name=None)

        # 合并所有工作表的数据
        df_list = []
        for sheet_name, sheet_data in all_sheets.items():
            # 跳过空的工作表
            if not sheet_data.empty:
                df_list.append(sheet_data)
                print(f"读取工作表 '{sheet_name}': {len(sheet_data)} 条数据")

        # 合并所有数据
        df = pd.concat(df_list, ignore_index=True)
        print(f"合并后总数据量: {len(df):,} 条")

        # 数据清洗
        # 确保comment列存在
        if 'comment' in df.columns:
            df['comment'] = df['comment'].astype(str).str.strip()
        else:
            print("警告: 未找到'comment'列，尝试使用第一列作为comment")
            df['comment'] = df.iloc[:, 0].astype(str).str.strip()

        df = df[df['comment'].str.len() > 0]

        # 处理时间列
        if 'created_time' in df.columns:
            df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')
            df = df.dropna(subset=['created_time'])
            print(f"时间范围: {df['created_time'].min()} 至 {df['created_time'].max()}")
        elif 'created_time' in df.columns:
            df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')
            df = df.dropna(subset=['created_time'])
            print(f"时间范围: {df['created_time'].min()} 至 {df['created_time'].max()}")

        return df
    except Exception as e:
        print(f"数据加载失败: {e}")
        exit()


# ==================== 情感分析核心 ====================
def analyze_sentiment(df):
    """使用SnowNLP进行基础情感分析"""
    print("\n开始基础情感分析...")
    df['sentiment_score'] = df['comment'].progress_apply(
        lambda x: SnowNLP(x).sentiments if len(x) > 1 else 0.5)

    # 动态调整阈值
    mean_score = df['sentiment_score'].mean()
    low_thresh = max(0.1, mean_score - 0.2)
    high_thresh = min(0.9, mean_score + 0.2)

    df['sentiment'] = pd.cut(df['sentiment_score'],
                             bins=[0, low_thresh, high_thresh, 1],
                             labels=['消极', '中立', '积极'])

    return df


def save_results(df):
    """保存基础情感分析结果"""
    print("\n保存分析结果...")

    # 分割保存数据
    max_rows_per_file = 200000  # 每个文件20万行
    total_rows = len(df)

    if total_rows <= max_rows_per_file:
        # 数据量小，直接保存
        df.to_excel(os.path.join(RESULT_DIR, '基础情感分析结果.xlsx'), index=False)
        print(f"基础情感分析结果已保存至: 基础情感分析结果.xlsx")
    else:
        # 数据量大，分割保存
        num_files = (total_rows + max_rows_per_file - 1) // max_rows_per_file  # 向上取整

        for i in range(num_files):
            start_idx = i * max_rows_per_file
            end_idx = min((i + 1) * max_rows_per_file, total_rows)
            df_part = df.iloc[start_idx:end_idx]

            filename = f'基础情感分析结果_第{i + 1:02d}部分_{start_idx + 1:07d}-{end_idx:07d}行.xlsx'
            file_path = os.path.join(RESULT_DIR, filename)
            df_part.to_excel(file_path, index=False)
            print(f"已保存部分 {i + 1}/{num_files}: {filename} (共{len(df_part):,}行)")

        # 创建索引文件说明
        with open(os.path.join(RESULT_DIR, '文件分割说明.txt'), 'w', encoding='utf-8') as f:
            f.write("=== 文件分割说明 ===\n\n")
            f.write(f"原始数据总量: {total_rows:,} 行\n")
            f.write(f"分割文件数: {num_files} 个\n")
            f.write(f"每个文件最多: {max_rows_per_file:,} 行\n\n")
            f.write("文件列表:\n")
            for i in range(num_files):
                start_idx = i * max_rows_per_file
                end_idx = min((i + 1) * max_rows_per_file, total_rows)
                f.write(f"第{i + 1:02d}部分: {start_idx + 1:07d}-{end_idx:07d}行\n")


# ==================== 可视化 ====================
def generate_visualizations(df):
    """生成可视化结果"""
    print("\n生成可视化结果...")

    # 1. 情感分布图
    plot_sentiment_distribution(df)

    # 2. 词云图
    generate_wordclouds(df)

    # 3. 时间趋势图
    if 'created_time' in df.columns:
        plot_temporal_trends(df)
        plot_focus_trends_2024(df)  # 新增：专门展示2024年后的趋势


def plot_sentiment_distribution(df):
    """绘制情感分布图"""
    plt.figure(figsize=(10, 8))

    # 基础情感分布
    df['sentiment'].value_counts().plot.pie(
        autopct='%1.1f%%',
        colors=['#ff9999', '#ffcc99', '#66b3ff'],
        shadow=True,
        startangle=90,
        textprops={'fontproperties': fm.FontProperties(fname=FONT_PATH)} if FONT_PATH else None
    )
    plt.title('基础情感分布', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, '情感分布图.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成情感分布图")


def generate_wordclouds(df):
    """生成词云图"""
    wc_font_path = FONT_PATH if FONT_PATH else 'simhei.ttf'

    # 生成整体词云
    text = ' '.join(df['comment'])
    if text:
        wc = WordCloud(
            font_path=wc_font_path,
            width=800,
            height=600,
            background_color='white',
            max_words=200,
            collocations=False
        ).generate(text)

        plt.figure(figsize=(10, 6))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title('评论词云', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
        plt.savefig(os.path.join(RESULT_DIR, '整体词云.png'), dpi=300, bbox_inches='tight')
        plt.close()

    print("已生成词云图")


def plot_temporal_trends(df):
    """绘制时间趋势图（按天）"""
    if 'created_time' not in df.columns:
        return

    print("\n生成时间趋势图（按天）...")

    # 1. 按天聚合数据
    df['date'] = df['created_time'].dt.date
    daily_counts = df.groupby(['date', 'sentiment']).size().unstack(fill_value=0)

    # 2. 计算每日评论总数
    daily_counts['total'] = daily_counts.sum(axis=1)

    # 3. 计算每日情感比例
    for col in ['积极', '中立', '消极']:
        if col in daily_counts.columns:
            daily_counts[f'{col}_ratio'] = daily_counts[col] / daily_counts['total']

    # 4. 绘图
    plt.figure(figsize=(16, 8))

    # 绘制情感数量趋势
    plt.subplot(2, 1, 1)
    for col in ['积极', '中立', '消极']:
        if col in daily_counts.columns:
            plt.plot(daily_counts.index, daily_counts[col],
                     label=col, marker='o', linewidth=2)

    # 添加2024-05-27标记线
    special_date = datetime.strptime(SPECIAL_DATE, '%Y-%m-%d').date()
    if special_date in daily_counts.index:
        plt.axvline(x=special_date, color='red', linestyle='--', linewidth=2, alpha=0.7)
        plt.text(special_date, plt.ylim()[1] * 0.9, '2024-05-27',
                 rotation=90, verticalalignment='top',
                 fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.title('每日情感评论数量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.ylabel('评论数量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 绘制情感比例趋势
    plt.subplot(2, 1, 2)
    for col in ['积极', '中立', '消极']:
        if f'{col}_ratio' in daily_counts.columns:
            plt.plot(daily_counts.index, daily_counts[f'{col}_ratio'],
                     label=f'{col}比例', marker='o', linewidth=2)

    # 添加2024-05-27标记线
    if special_date in daily_counts.index:
        plt.axvline(x=special_date, color='red', linestyle='--', linewidth=2, alpha=0.7)
        plt.text(special_date, plt.ylim()[1] * 0.9, '2024-05-27',
                 rotation=90, verticalalignment='top',
                 fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.title('每日情感评论比例', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.ylabel('比例', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(os.path.join(RESULT_DIR, '时间趋势图_按天.png'),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成按天的时间趋势图")


def plot_focus_trends_2024(df):
    """专门展示2024年后的趋势，重点突出"""
    if 'created_time' not in df.columns:
        return

    print("\n生成2024年后重点趋势图...")

    # 筛选2024年及以后的数据
    df_2024 = df[df['created_time'] >= '2024-01-01'].copy()

    if len(df_2024) == 0:
        print("警告：没有2024年及以后的数据")
        return

    # 按月聚合数据（2024年后数据较多，按月聚合更清晰）
    df_2024['year_month'] = df_2024['created_time'].dt.to_period('M')
    monthly_counts = df_2024.groupby(['year_month', 'sentiment']).size().unstack(fill_value=0)

    # 转换为时间索引
    monthly_counts.index = monthly_counts.index.to_timestamp()

    # 计算每月评论总数和比例
    monthly_counts['total'] = monthly_counts.sum(axis=1)
    for col in ['积极', '中立', '消极']:
        if col in monthly_counts.columns:
            monthly_counts[f'{col}_ratio'] = monthly_counts[col] / monthly_counts['total']

    # 创建重点趋势图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    # 1. 月度情感数量趋势
    colors = {'积极': '#66b3ff', '中立': '#ffcc99', '消极': '#ff9999'}
    for col in ['积极', '中立', '消极']:
        if col in monthly_counts.columns:
            ax1.plot(monthly_counts.index, monthly_counts[col],
                     label=col, marker='o', linewidth=3, color=colors[col])

    # 添加2024-05-27标记线
    special_date = datetime.strptime(SPECIAL_DATE, '%Y-%m-%d')
    ax1.axvline(x=special_date, color='red', linestyle='--', linewidth=3, alpha=0.8, label='关键时间点')

    # 在标记点添加注释
    ax1.annotate('2024-05-27',
                 xy=(special_date, ax1.get_ylim()[1] * 0.8),
                 xytext=(special_date, ax1.get_ylim()[1] * 0.9),
                 arrowprops=dict(arrowstyle='->', color='red', lw=2),
                 fontsize=12, color='red',
                 fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    ax1.set_title('2024年后月度情感评论数量趋势（重点展示）',
                  fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None,
                  fontsize=14, fontweight='bold')
    ax1.set_ylabel('评论数量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    ax1.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    ax1.grid(True, linestyle='--', alpha=0.3)

    # 设置x轴格式
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 2. 月度情感比例趋势
    for col in ['积极', '中立', '消极']:
        if f'{col}_ratio' in monthly_counts.columns:
            ax2.plot(monthly_counts.index, monthly_counts[f'{col}_ratio'],
                     label=f'{col}比例', marker='s', linewidth=2, color=colors[col])

    # 添加2024-05-27标记线
    ax2.axvline(x=special_date, color='red', linestyle='--', linewidth=3, alpha=0.8, label='关键时间点')

    ax2.set_title('2024年后月度情感评论比例趋势',
                  fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None,
                  fontsize=14, fontweight='bold')
    ax2.set_ylabel('比例', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    ax2.set_xlabel('时间', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    ax2.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    ax2.grid(True, linestyle='--', alpha=0.3)

    # 设置x轴格式
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(os.path.join(RESULT_DIR, '2024年后重点趋势图.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    print("已生成2024年后重点趋势图")

    # 额外生成2024年后的日趋势图（如果数据量适中）
    if len(df_2024) < 10000:  # 如果数据量不是特别大，生成日趋势图
        plot_daily_trends_2024(df_2024)


def plot_daily_trends_2024(df_2024):
    """生成2024年后的日趋势图"""
    print("\n生成2024年后日趋势图...")

    # 按天聚合数据
    df_2024['date'] = df_2024['created_time'].dt.date
    daily_counts_2024 = df_2024.groupby(['date', 'sentiment']).size().unstack(fill_value=0)

    # 计算每日评论总数和比例
    daily_counts_2024['total'] = daily_counts_2024.sum(axis=1)
    for col in ['积极', '中立', '消极']:
        if col in daily_counts_2024.columns:
            daily_counts_2024[f'{col}_ratio'] = daily_counts_2024[col] / daily_counts_2024['total']

    # 创建日趋势图
    plt.figure(figsize=(16, 12))

    # 1. 日评论数量趋势
    plt.subplot(3, 1, 1)
    colors = {'积极': '#66b3ff', '中立': '#ffcc99', '消极': '#ff9999'}
    for col in ['积极', '中立', '消极']:
        if col in daily_counts_2024.columns:
            plt.plot(daily_counts_2024.index, daily_counts_2024[col],
                     label=col, linewidth=1.5, color=colors[col], alpha=0.8)

    # 添加2024-05-27标记线
    special_date = datetime.strptime(SPECIAL_DATE, '%Y-%m-%d').date()
    if special_date in daily_counts_2024.index:
        plt.axvline(x=special_date, color='red', linestyle='--', linewidth=2, alpha=0.8)
        plt.text(special_date, plt.ylim()[1] * 0.8, '2024-05-27',
                 rotation=90, verticalalignment='top', color='red', fontweight='bold',
                 fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.title('2024年后每日情感评论数量趋势',
              fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None,
              fontsize=12, fontweight='bold')
    plt.ylabel('评论数量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 2. 日评论比例趋势
    plt.subplot(3, 1, 2)
    for col in ['积极', '中立', '消极']:
        if f'{col}_ratio' in daily_counts_2024.columns:
            plt.plot(daily_counts_2024.index, daily_counts_2024[f'{col}_ratio'],
                     label=f'{col}比例', linewidth=1.5, color=colors[col], alpha=0.8)

    # 添加2024-05-27标记线
    if special_date in daily_counts_2024.index:
        plt.axvline(x=special_date, color='red', linestyle='--', linewidth=2, alpha=0.8)
        plt.text(special_date, plt.ylim()[1] * 0.8, '2024-05-27',
                 rotation=90, verticalalignment='top', color='red', fontweight='bold',
                 fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.title('2024年后每日情感评论比例趋势',
              fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None,
              fontsize=12, fontweight='bold')
    plt.ylabel('比例', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 3. 日评论总量趋势
    plt.subplot(3, 1, 3)
    plt.plot(daily_counts_2024.index, daily_counts_2024['total'],
             label='总评论量', linewidth=2, color='purple', alpha=0.8)

    # 添加2024-05-27标记线
    if special_date in daily_counts_2024.index:
        plt.axvline(x=special_date, color='red', linestyle='--', linewidth=2, alpha=0.8)
        plt.text(special_date, plt.ylim()[1] * 0.8, '2024-05-27',
                 rotation=90, verticalalignment='top', color='red', fontweight='bold',
                 fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.title('2024年后每日评论总量趋势',
              fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None,
              fontsize=12, fontweight='bold')
    plt.ylabel('评论总量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.xlabel('日期', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(os.path.join(RESULT_DIR, '2024年后日趋势图.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    print("已生成2024年后日趋势图")


def generate_report(df):
    """生成分析报告"""
    report_path = os.path.join(RESULT_DIR, '基础情感分析报告.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== 抖音评论基础情感分析报告 ===\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析评论数: {len(df):,}\n\n")

        # 基础情感分布
        f.write("【基础情感分布】\n")
        for sentiment, count in df['sentiment'].value_counts().items():
            f.write(f"{sentiment}: {count:,} ({count / len(df):.1%})\n")

        # 情感分数统计
        f.write(f"\n【情感分数统计】\n")
        f.write(f"平均情感分数: {df['sentiment_score'].mean():.3f}\n")
        f.write(f"情感分数中位数: {df['sentiment_score'].median():.3f}\n")
        f.write(f"情感分数标准差: {df['sentiment_score'].std():.3f}\n")

        # 时间分布统计
        if 'created_time' in df.columns:
            f.write(f"\n【时间分布统计】\n")
            f.write(f"数据时间范围: {df['created_time'].min()} 至 {df['created_time'].max()}\n")

            # 2024年后的数据统计
            df_2024 = df[df['created_time'] >= '2024-01-01']
            if len(df_2024) > 0:
                f.write(f"2024年及以后数据量: {len(df_2024):,} ({len(df_2024) / len(df):.1%})\n")
                f.write(f"2024年后情感分布:\n")
                for sentiment, count in df_2024['sentiment'].value_counts().items():
                    f.write(f"  {sentiment}: {count:,} ({count / len(df_2024):.1%})\n")

            # 特殊时间点前后统计
            special_date = datetime.strptime(SPECIAL_DATE, '%Y-%m-%d')
            before_special = df[df['created_time'] < special_date]
            after_special = df[df['created_time'] >= special_date]

            if len(before_special) > 0 and len(after_special) > 0:
                f.write(f"\n【{SPECIAL_DATE}前后对比】\n")
                f.write(f"之前数据量: {len(before_special):,}\n")
                f.write(f"之后数据量: {len(after_special):,}\n")
                f.write(f"之前平均情感分: {before_special['sentiment_score'].mean():.3f}\n")
                f.write(f"之后平均情感分: {after_special['sentiment_score'].mean():.3f}\n")

        # 数据质量说明
        f.write("\n【注意事项】\n")
        f.write("1. 本分析基于SnowNLP情感分析算法\n")
        f.write("2. 情感分数范围: 0-1，越接近1表示越积极\n")
        f.write("3. 时间趋势分析基于评论发布时间\n")
        f.write(f"4. 重点关注2024年后的数据趋势，特别标记了{SPECIAL_DATE}时间点\n")

    print(f"分析报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    print("=" * 50)
    print("抖音评论情感分析系统（基础版）")
    print("支持多工作表数据分析")
    print(f"重点关注2024年后数据，标记时间点: {SPECIAL_DATE}")
    print("=" * 50)

    # 初始化结果目录
    if os.path.exists(RESULT_DIR):
        shutil.rmtree(RESULT_DIR)
    os.makedirs(RESULT_DIR)

    # 1. 加载数据
    df = load_data()

    # 2. 基础情感分析
    df = analyze_sentiment(df)

    # 3. 保存结果
    save_results(df)

    # 4. 可视化
    generate_visualizations(df)

    # 5. 生成报告
    generate_report(df)

    print("\n" + "=" * 50)
    print(f"分析完成！所有结果已保存到 {RESULT_DIR} 目录")
    print(f"特别关注2024年后的趋势图，并在{SPECIAL_DATE}添加了标记")
    print("=" * 50)


if __name__ == '__main__':
    main()