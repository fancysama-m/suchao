# -*- coding: utf-8 -*-
"""
抖音评论-预答辩后-情感分析（三类词表版）
分类：积极支持、中立理性、消极反对
支持多工作表数据分析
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
RESULT_DIR = 'BY抖音-官方媒体-三类情感分析结果'
os.makedirs(RESULT_DIR, exist_ok=True)

# 三类自定义词表文件
POSITIVE_DICT = 'BY01抖音-积极支持词表.txt'
NEUTRAL_DICT = 'BY01抖音-中立理性词表.txt'
NEGATIVE_DICT = 'BY01抖音-消极反对词表.txt'

# 否定词表
NEGATION_WORDS = {'不', '没', '无', '非', '莫', '勿', '未', '否', '别', '甭'}

# 数据文件
DATA_FILE = '12整理-抖音-官方.xlsx'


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


# ==================== 三类词典处理 ====================
def load_three_category_dicts():
    """加载三类词典"""
    print("\n=== 加载三类情感词典 ===")

    def load_dict(file_path):
        """加载词典并保留短语"""
        if not os.path.exists(file_path):
            print(f"警告：未找到词典文件: {file_path}，将使用空词典")
            return []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                phrases = [line.strip() for line in f if line.strip()]
                return sorted(list(set(phrases)), key=len, reverse=True)
        except Exception as e:
            print(f"读取词典文件 {file_path} 出错: {e}")
            return []

    try:
        # 确保三个词典文件存在
        required_files = [POSITIVE_DICT, NEUTRAL_DICT, NEGATIVE_DICT]
        for file in required_files:
            if not os.path.exists(file):
                print(f"错误：缺少必要的词典文件: {file}")
                print(f"当前目录内容: {os.listdir()}")
                # 返回空词典而不是退出，避免程序崩溃
                return [], [], []

        pos_phrases = load_dict(POSITIVE_DICT)
        neutral_phrases = load_dict(NEUTRAL_DICT)
        neg_phrases = load_dict(NEGATIVE_DICT)

        # 检查词典冲突
        check_dict_conflicts(pos_phrases, neutral_phrases, neg_phrases)

        # 保存实际使用的词典
        save_used_dicts(pos_phrases, neutral_phrases, neg_phrases)

        return pos_phrases, neutral_phrases, neg_phrases
    except Exception as e:
        print(f"加载词典时发生意外错误: {e}")
        # 返回空词典而不是None
        return [], [], []


def check_dict_conflicts(pos, neutral, neg):
    """三类词典冲突检查"""

    def get_words(phrases):
        words = set()
        for phrase in phrases:
            words.update(jieba.lcut(phrase))
        return words

    pos_words = get_words(pos)
    neutral_words = get_words(neutral)
    neg_words = get_words(neg)

    conflicts = {
        'pos_neutral': pos_words & neutral_words,
        'pos_neg': pos_words & neg_words,
        'neutral_neg': neutral_words & neg_words
    }

    has_conflict = False
    for conflict_type, words in conflicts.items():
        if words:
            has_conflict = True
            print(f"严重警告: 发现 {len(words)} 个词同时存在于 {conflict_type.replace('_', ' 和 ')} 词典中")
            print("示例冲突词:", ", ".join(list(words)[:5]))

    if has_conflict:
        print("\n建议: 请彻底清理词典中的重复词，确保每个词/短语只属于一个类别")
        # 生成冲突词报告
        with open(os.path.join(RESULT_DIR, '词典冲突词报告.txt'), 'w', encoding='utf-8') as f:
            for conflict_type, words in conflicts.items():
                if words:
                    f.write(f"=== {conflict_type.replace('_', ' 和 ')} 冲突 ===\n")
                    f.write("\n".join(sorted(words)) + "\n\n")


def save_used_dicts(pos, neutral, neg):
    """保存实际使用的词典副本"""
    for phrases, name in zip([pos, neutral, neg],
                             ['积极支持词', '中立理性词', '消极反对词']):
        with open(os.path.join(RESULT_DIR, f'实际使用的_{name}.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(sorted(phrases)))


def enhance_jieba(pos_phrases, neutral_phrases, neg_phrases):
    """增强分词设置"""
    print("\n增强分词设置...")
    jieba.initialize()

    # 添加所有短语到分词词典
    all_phrases = pos_phrases + neutral_phrases + neg_phrases
    for phrase in all_phrases:
        jieba.add_word(phrase, freq=1000000)

    print(f"已添加 {len(all_phrases)} 个情感短语到分词词典")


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

    # 仅返回基础情感分析结果，不包含 three_category
    return df


def three_category_analysis(df, pos_phrases, neutral_phrases, neg_phrases):
    """三类情感分析"""
    print("\n开始三类情感分析...")

    def classify_comment(text):
        """分类逻辑"""
        # 短语匹配优先
        found_phrases = {
            'positive': [p for p in pos_phrases if p in text],
            'neutral': [p for p in neutral_phrases if p in text],
            'negative': [p for p in neg_phrases if p in text]
        }

        # 单词级分析（带否定词处理）
        words = pseg.cut(text)
        word_scores = {'positive': 0, 'neutral': 0, 'negative': 0}
        negated = False

        for word, flag in words:
            # 处理否定词
            if word in NEGATION_WORDS:
                negated = True
                continue

            # 分类单词
            category = None
            if word in set(w for p in pos_phrases for w in jieba.lcut(p)):
                category = 'negative' if negated else 'positive'
            elif word in set(w for p in neg_phrases for w in jieba.lcut(p)):
                category = 'positive' if negated else 'negative'
            elif word in set(w for p in neutral_phrases for w in jieba.lcut(p)):
                category = 'neutral'

            if category:
                word_scores[category] += 1
                negated = False

        # 合并短语和单词得分
        total_scores = {
            'positive': len(found_phrases['positive']) * 3 + word_scores['positive'],
            'neutral': len(found_phrases['neutral']) * 3 + word_scores['neutral'],
            'negative': len(found_phrases['negative']) * 3 + word_scores['negative']
        }

        # 返回得分最高的类别
        if sum(total_scores.values()) == 0:
            return 'neutral'
        return max(total_scores.items(), key=lambda x: x[1])[0]

    # 应用分类
    df['three_category'] = df['comment'].progress_apply(classify_comment)

    # 统计词频
    counters = {
        'positive': Counter(),
        'neutral': Counter(),
        'negative': Counter()
    }

    for _, row in tqdm(df.iterrows(), total=len(df), desc="统计情感词"):
        text = row['comment']
        for phrase in pos_phrases:
            if phrase in text:
                counters['positive'][phrase] += 1
        for phrase in neg_phrases:
            if phrase in text:
                counters['negative'][phrase] += 1
        for phrase in neutral_phrases:
            if phrase in text:
                counters['neutral'][phrase] += 1

    # 保存结果
    save_three_category_stats(counters)

    # ==================== 修改部分：分割保存数据 ====================
    max_rows_per_file = 200000  # 每个文件20万行
    total_rows = len(df)

    if total_rows <= max_rows_per_file:
        # 数据量小，直接保存
        df.to_excel(os.path.join(RESULT_DIR, 'BY抖音-预答辩后-官方媒体-三类情感分析结果.xlsx'), index=False)
        print(f"三类情感分析结果已保存至: BY抖音-预答辩后-官方媒体-三类情感分析结果.xlsx")
    else:
        # 数据量大，分割保存
        num_files = (total_rows + max_rows_per_file - 1) // max_rows_per_file  # 向上取整

        for i in range(num_files):
            start_idx = i * max_rows_per_file
            end_idx = min((i + 1) * max_rows_per_file, total_rows)
            df_part = df.iloc[start_idx:end_idx]

            filename = f'BY抖音-预答辩后-官方媒体-三类情感分析结果_第{i + 1:02d}部分_{start_idx + 1:07d}-{end_idx:07d}行.xlsx'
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

    # ==================== 修改结束 ====================

    return {
        'pos_counter': counters['positive'],
        'neutral_counter': counters['neutral'],
        'neg_counter': counters['negative'],
        'category_distribution': df['three_category'].value_counts(normalize=True).to_dict()
    }


def save_three_category_stats(counters):
    """保存三类情感统计结果"""
    top_n = 50
    stats_data = []

    for cat in ['positive', 'neutral', 'negative']:
        top_items = counters[cat].most_common(top_n)
        stats_data.append({
            'category': cat,
            'top_words': [f"{word}({count})" for word, count in top_items]
        })

    # 创建DataFrame
    max_len = max(len(d['top_words']) for d in stats_data)
    for d in stats_data:
        d['top_words'] += [''] * (max_len - len(d['top_words']))

    stats_df = pd.DataFrame({
        '排名': range(1, max_len + 1),
        '高频积极词': stats_data[0]['top_words'],
        '高频中立词': stats_data[1]['top_words'],
        '高频消极词': stats_data[2]['top_words']
    })

    stats_path = os.path.join(RESULT_DIR, 'BY抖音-预答辩后-官方媒体-三类情感词统计.xlsx')
    stats_df.to_excel(stats_path, index=False)
    print(f"BY抖音-预答辩后-官方媒体-三类情感词统计已保存至: {stats_path}")


# ==================== 可视化 ====================
def generate_visualizations(df, pos, neutral, neg):
    """生成可视化结果"""
    print("\n生成可视化结果...")

    # 1. 情感分布图
    plot_three_category_distribution(df)

    # 2. 高频词图
    plot_three_category_top_words(pos, neutral, neg)

    # 3. 词云图
    generate_wordclouds(df)

    # 4. 时间趋势图
    if 'created_time' in df.columns:
        plot_temporal_trends(df)


def plot_three_category_distribution(df):
    """绘制三类情感分布图"""
    plt.figure(figsize=(14, 6))

    # 基础情感分布
    plt.subplot(1, 2, 1)
    df['sentiment'].value_counts().plot.pie(
        autopct='%1.1f%%',
        colors=['#ff9999', '#ffcc99', '#66b3ff'],
        shadow=True,
        startangle=90,
        textprops={'fontproperties': fm.FontProperties(fname=FONT_PATH)} if FONT_PATH else None
    )
    plt.title('基础情感分布', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    # 三类分布
    plt.subplot(1, 2, 2)
    df['three_category'].value_counts().plot.pie(
        autopct='%1.1f%%',
        colors=['#66b3ff', '#ffcc99', '#ff9999'],
        shadow=True,
        startangle=90,
        textprops={'fontproperties': fm.FontProperties(fname=FONT_PATH)} if FONT_PATH else None
    )
    plt.title('三类情感分布', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, '情感分布对比.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("已生成情感分布图")


def plot_three_category_top_words(pos, neutral, neg):
    """绘制三类高频词图"""
    colors = {
        'positive': '#66b3ff',
        'neutral': '#ffcc99',
        'negative': '#ff9999'
    }

    for counter, name in zip([pos, neutral, neg], ['positive', 'neutral', 'negative']):
        plt.figure(figsize=(12, 8))
        top_words = counter.most_common(20)

        # 处理长短语显示
        words = [w[0][:15] + '...' if len(w[0]) > 15 else w[0] for w in top_words]
        counts = [w[1] for w in top_words]

        plt.barh(words, counts, color=colors[name])
        plt.title(f'Top 20 {name}情感词', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
        plt.xlabel('出现次数', fontproperties=fm.FontProperties(fname=FONT_PATH) if FONT_PATH else None)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULT_DIR, f'高频{name}词.png'), dpi=300, bbox_inches='tight')
        plt.close()

    print("已生成高频情感词图")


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


def generate_report(df, pos, neutral, neg):
    """生成分析报告"""
    report_path = os.path.join(RESULT_DIR, 'BY抖音-官方媒体-三类情感分析报告.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== BY抖音-预答辩后-官方媒体-三类情感分析报告 ===\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"分析评论数: {len(df):,}\n\n")

        # 基础情感分布
        f.write("【基础情感分布】\n")
        for sentiment, count in df['sentiment'].value_counts().items():
            f.write(f"{sentiment}: {count:,} ({count / len(df):.1%})\n")

        # 三类分布
        f.write("\n【三类情感分布】\n")
        for category, count in df['three_category'].value_counts().items():
            f.write(f"{category}: {count:,} ({count / len(df):.1%})\n")

        # 高频词报告
        for counter, name in zip([pos, neutral, neg], ['积极', '中立', '消极']):
            f.write(f"\n【高频{name}词 Top10】\n")
            for word, count in counter.most_common(10):
                f.write(f"{word}: {count}\n")

        # 数据质量说明
        f.write("\n【注意事项】\n")
        f.write("1. 本分析基于自定义三类词典，准确性取决于词典质量\n")
        f.write("2. 已处理否定词和短语匹配，但复杂表达仍可能分类错误\n")
        f.write("3. 建议人工检查生成的验证样本评估分类质量\n")

    print(f"分析报告已保存至: {report_path}")


# ==================== 主函数 ====================
def main():
    print("=" * 50)
    print("抖音-预答辩后-官方媒体-情感分析系统（三类词表版）")
    print("支持多工作表数据分析")
    print("=" * 50)

    # 初始化结果目录
    if os.path.exists(RESULT_DIR):
        shutil.rmtree(RESULT_DIR)
    os.makedirs(RESULT_DIR)

    # 1. 加载三类词典
    pos_phrases, neutral_phrases, neg_phrases = load_three_category_dicts()

    # 2. 增强分词设置
    enhance_jieba(pos_phrases, neutral_phrases, neg_phrases)

    # 3. 加载数据
    df = load_data()

    # 4. 基础情感分析
    df = analyze_sentiment(df)

    # 5. 三类情感分析
    analysis_results = three_category_analysis(df, pos_phrases, neutral_phrases, neg_phrases)
    pos_counter = analysis_results['pos_counter']
    neutral_counter = analysis_results['neutral_counter']
    neg_counter = analysis_results['neg_counter']

    # 6. 可视化
    generate_visualizations(df, pos_counter, neutral_counter, neg_counter)

    # 7. 验证与报告
    validate_classification(df)
    generate_report(df, pos_counter, neutral_counter, neg_counter)

    print("\n" + "=" * 50)
    print(f"分析完成！所有结果已保存到 {RESULT_DIR} 目录")
    print("=" * 50)


if __name__ == '__main__':
    main()