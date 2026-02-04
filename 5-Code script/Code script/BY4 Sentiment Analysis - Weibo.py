# -*- coding: utf-8 -*-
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
RESULT_DIR = 'BY微博-三方主体议程-情感分析结果'
os.makedirs(RESULT_DIR, exist_ok=True)

# 数据文件
DATA_FILE = '1微博评论合集-2时间格式统一后及合并三方主体.xlsx'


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

        # 检查sentiment列是否存在
        if 'sentiment' not in df.columns:
            print("错误: 数据中未找到'sentiment'列，请确保数据包含情感分析结果")
            exit()

        # 标准化sentiment列的值（中文转英文）
        def standardize_sentiment(val):
            val_str = str(val).strip().lower()
            if '积极' in val_str or 'positive' in val_str or 'pos' in val_str:
                return 'positive'
            elif '消极' in val_str or 'negative' in val_str or 'neg' in val_str:
                return 'negative'
            elif '中立' in val_str or 'neutral' in val_str or 'neu' in val_str:
                return 'neutral'
            else:
                return 'neutral'  # 默认为中立

        df['three_category'] = df['sentiment'].apply(standardize_sentiment)
        print(f"情感分布统计:")
        print(df['three_category'].value_counts())

        # 处理时间列
        if 'created_time' in df.columns:
            df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')
            df = df.dropna(subset=['created_time'])
            print(f"时间范围: {df['created_time'].min()} 至 {df['created_time'].max()}")

        return df
    except Exception as e:
        print(f"数据加载失败: {e}")
        exit()


# ==================== 保存数据 ====================
def save_data(df):
    """保存处理后的数据"""
    print("\n开始保存数据...")

    # 根据数据量决定是否分割保存
    max_rows_per_file = 200000  # 每个文件20万行
    total_rows = len(df)

    if total_rows <= max_rows_per_file:
        # 数据量小，直接保存
        df.to_excel(os.path.join(RESULT_DIR, 'BY微博三类情感分析结果.xlsx'), index=False)
        print(f"三类情感分析结果已保存至: BY微博三类情感分析结果.xlsx")
    else:
        # 数据量大，分割保存
        num_files = (total_rows + max_rows_per_file - 1) // max_rows_per_file  # 向上取整

        for i in range(num_files):
            start_idx = i * max_rows_per_file
            end_idx = min((i + 1) * max_rows_per_file, total_rows)
            df_part = df.iloc[start_idx:end_idx]

            filename = f'BY微博三类情感分析结果_第{i + 1:02d}部分_{start_idx + 1:07d}-{end_idx:07d}行.xlsx'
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
    plot_three_category_distribution(df)

    # 2. 词云图
    generate_wordclouds(df)

    # 3. 时间趋势图
    if 'created_time' in df.columns:
        plot_temporal_trends(df)


def plot_three_category_distribution(df):
    """绘制三类情感分布图"""
    plt.figure(figsize=(10, 6))

    # 计算各类别数量和百分比
    counts = df['three_category'].value_counts()
    percentages = counts / len(df) * 100

    # 创建饼图
    colors = ['#66b3ff', '#ffcc99', '#ff9999']
    labels = [f'{cat}\n{counts[cat]:,}条\n({percentages[cat]:.1f}%)'
              for cat in counts.index]

    plt.pie(counts.values, labels=labels, colors=colors,
            autopct='', shadow=True, startangle=90,
            textprops={'fontproperties': fm.FontProperties(fname=FONT_PATH)} if FONT_PATH else None)

    plt.title('三类情感分布', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, '情感分布对比.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成情感分布图")


def generate_wordclouds(df):
    """生成三类词云图"""
    wc_font_path = FONT_PATH if FONT_PATH else 'simhei.ttf'

    categories = {
        'positive': (df['three_category'] == 'positive', '#66b3ff'),
        'neutral': (df['three_category'] == 'neutral', '#ffcc99'),
        'negative': (df['three_category'] == 'negative', '#ff9999')
    }

    for name, (condition, color) in categories.items():
        text = ' '.join(df[condition]['comment'])
        if text:
            wc = WordCloud(
                font_path=wc_font_path,
                width=800,
                height=600,
                background_color='white',
                max_words=200,
                collocations=False,
                color_func=lambda *args, **kwargs: color
            ).generate(text)

            plt.figure(figsize=(10, 6))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.title(f'{name}评论词云', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
            plt.savefig(os.path.join(RESULT_DIR, f'{name}词云.png'), dpi=300, bbox_inches='tight')
            plt.close()

    print("已生成三类词云图")


def plot_temporal_trends(df):
    """绘制时间趋势图（按天）"""
    if 'created_time' not in df.columns:
        return

    print("\n生成时间趋势图（按天）...")

    # 1. 按天聚合数据
    df['date'] = df['created_time'].dt.date
    daily_counts = df.groupby(['date', 'three_category']).size().unstack(fill_value=0)

    # 2. 计算每日评论总数
    daily_counts['total'] = daily_counts.sum(axis=1)

    # 3. 计算每日情感比例
    for col in ['positive', 'neutral', 'negative']:
        if col in daily_counts.columns:
            daily_counts[f'{col}_ratio'] = daily_counts[col] / daily_counts['total']

    # 4. 绘图
    plt.figure(figsize=(16, 8))

    # 绘制情感数量趋势
    plt.subplot(2, 1, 1)
    for col in ['positive', 'neutral', 'negative']:
        if col in daily_counts.columns:
            plt.plot(daily_counts.index, daily_counts[col],
                     label=col, marker='o', linewidth=2)

    plt.title('每日情感评论数量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.ylabel('评论数量', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.legend(prop=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
    plt.grid(True, linestyle='--', alpha=0.3)

    # 绘制情感比例趋势
    plt.subplot(2, 1, 2)
    for col in ['positive', 'neutral', 'negative']:
        if f'{col}_ratio' in daily_counts.columns:
            plt.plot(daily_counts.index, daily_counts[f'{col}_ratio'],
                     label=f'{col}比例', marker='o', linewidth=2)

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


def validate_classification(df, sample_size=20):
    """分类结果验证"""
    print("\n进行分类结果抽样验证...")

    samples = {}
    for category in ['positive', 'neutral', 'negative']:
        cat_df = df[df['three_category'] == category]
        samples[category] = cat_df.sample(min(sample_size, len(cat_df))) if len(cat_df) > 0 else pd.DataFrame()

    # 保存验证样本
    validation_samples = pd.concat(samples.values())
    validation_samples.to_excel(os.path.join(RESULT_DIR, 'BY分类验证样本.xlsx'), index=False)

    print(f"已保存 {len(validation_samples)} 条验证样本，请人工检查分类准确性")


def generate_report(df):
    """生成分析报告"""
    report_path = os.path.join(RESULT_DIR, 'BY微博三类情感分析报告.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== BY微博-三方主体议程-三类情感分析报告 ===\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析评论数: {len(df):,}\n\n")

        # 三类分布
        f.write("【三类情感分布】\n")
        for category, count in df['three_category'].value_counts().items():
            f.write(f"{category}: {count:,} ({count / len(df):.1%})\n")

        # 数据基本信息
        f.write("\n【数据基本信息】\n")
        if 'created_time' in df.columns:
            f.write(f"时间范围: {df['created_time'].min()} 至 {df['created_time'].max()}\n")

        # 评论长度统计
        df['comment_length'] = df['comment'].str.len()
        f.write(f"平均评论长度: {df['comment_length'].mean():.1f} 字符\n")
        f.write(f"最短评论: {df['comment_length'].min()} 字符\n")
        f.write(f"最长评论: {df['comment_length'].max()} 字符\n")

        # 工作表信息
        if '工作表名称' in df.columns or 'sheet_name' in df.columns:
            f.write("\n【工作表信息】\n")
            sheet_col = '工作表名称' if '工作表名称' in df.columns else 'sheet_name'
            sheet_counts = df[sheet_col].value_counts()
            for sheet, count in sheet_counts.items():
                f.write(f"{sheet}: {count:,} 条\n")


    print(f"分析报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    print("=" * 50)
    print("微博-三方主体议程-情感分析系统")
    print("支持多工作表数据分析")
    print("=" * 50)

    # 初始化结果目录
    if os.path.exists(RESULT_DIR):
        shutil.rmtree(RESULT_DIR)
    os.makedirs(RESULT_DIR)

    # 1. 加载数据
    df = load_data()

    # 2. 保存处理后的数据
    save_data(df)

    # 3. 可视化
    generate_visualizations(df)

    # 4. 验证与报告
    validate_classification(df)
    generate_report(df)

    print("\n" + "=" * 50)
    print(f"分析完成！所有结果已保存到 {RESULT_DIR} 目录")
    print("=" * 50)


if __name__ == '__main__':
    main()