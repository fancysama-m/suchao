# -*- coding: utf-8 -*-
"""
抖音主题建模分析完整代码 - 采样分析版
功能：数据采样、词云生成、词频统计、LDA主题建模、
     主题相关度矩阵的可视化与数据整理（cosine）、
     主题相关度矩阵的可视化与数据整理（hellinger）、主题相关度矩阵的可视化与数据整理（jaccard）、
     主题相似度网络、主题一致性分析（c_v指标）、自动主题数选择（肘部法则和最小值法）
所有结果自动保存到result文件夹
"""

import sys
import os
import warnings

warnings.filterwarnings('ignore')

# 检查numpy版本
try:
    import numpy as np

    print(f"numpy版本: {np.__version__}")
except Exception as e:
    print(f"numpy导入错误: {e}")
    print("请尝试: pip install numpy==1.21.6")
    sys.exit(1)

# 检查其他关键包
try:
    import pandas as pd
    import jieba
    import jieba.analyse
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from collections import Counter
    import seaborn as sns
    import shutil
    import networkx as nx
    from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
    from scipy.spatial.distance import jaccard
    from tqdm import tqdm
    from scipy.stats import ks_2samp

    # gensim相关导入
    from gensim import corpora, models
    import pyLDAvis
    import pyLDAvis.gensim_models as gensimvis
    from gensim.models import CoherenceModel

    print("所有包导入成功！")
except ImportError as e:
    print(f"包导入错误: {e}")
    print(
        "请安装所需包: pip install pandas jieba matplotlib seaborn wordcloud gensim pyLDAvis scikit-learn networkx tqdm")
    sys.exit(1)
except ValueError as e:
    print(f"numpy兼容性错误: {e}")
    print("请尝试: pip install numpy==1.21.6")
    sys.exit(1)

# ==================== 全局变量定义 ====================
# 创建结果文件夹
RESULT_DIR = 'BY抖音-三方主体-主题建模分析结果'


# 自定义hellinger函数
def hellinger(p, q):
    return np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2)


# 初始化设置
warnings.filterwarnings('ignore')
plt.style.use('ggplot')


# ==================== 字体设置 ====================
def set_chinese_font():
    """设置中文字体，解决中文显示问题"""
    try:
        font_paths = [
            'simhei.ttf',  # 项目目录下的字体
            'msyh.ttc',  # 微软雅黑
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            '/System/Library/Fonts/STHeiti Medium.ttc'  # Mac系统字体
        ]

        for font_path in font_paths:
            if os.path.exists(font_path):
                font_prop = font_manager.FontProperties(fname=font_path)
                plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
                plt.rcParams['axes.unicode_minus'] = False
                print(f"已设置中文字体: {font_path}")
                return font_path

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        print("使用系统默认中文字体名称")
        return None
    except Exception as e:
        print(f"设置中文字体失败: {e}")
        return None


# 全局字体设置
FONT_PATH = set_chinese_font()

# ==================== 检查点管理 ====================
import pickle
import json
from datetime import datetime

CHECKPOINT_DIR = os.path.join(RESULT_DIR, 'checkpoints')
CHECKPOINT_FILE = os.path.join(CHECKPOINT_DIR, 'progress_checkpoint.pkl')
CONFIG_FILE = os.path.join(CHECKPOINT_DIR, 'analysis_config.json')


def save_checkpoint(step_name, data, additional_info=None):
    """保存检查点"""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    checkpoint = {
        'step': step_name,
        'timestamp': datetime.now().isoformat(),
        'data': data,
        'additional_info': additional_info or {}
    }

    with open(CHECKPOINT_FILE, 'wb') as f:
        pickle.dump(checkpoint, f)

    print(f"检查点已保存: {step_name} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def load_checkpoint():
    """加载检查点"""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'rb') as f:
                checkpoint = pickle.load(f)
            print(f"检查点已加载: {checkpoint['step']} - {checkpoint['timestamp']}")
            return checkpoint
        except Exception as e:
            print(f"加载检查点失败: {e}")
    return None


def save_config(config):
    """保存配置"""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def load_config():
    """加载配置"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载配置失败: {e}")
    return None


def clear_checkpoints():
    """清除检查点"""
    if os.path.exists(CHECKPOINT_DIR):
        shutil.rmtree(CHECKPOINT_DIR)
        print("检查点已清除")


# ==================== 数据采样函数 ====================
def calculate_academic_sample_size(total_population, confidence_level=0.95, margin_of_error=0.03):
    """
    计算符合学术规范的采样大小
    基于有限总体校正公式
    """
    # Z值（95%置信水平对应1.96）
    z_score = 1.96

    # 保守估计p=0.5（最大方差）
    p = 0.5

    # 无限总体样本量公式
    n_infinite = (z_score ** 2 * p * (1 - p)) / (margin_of_error ** 2)

    # 有限总体校正
    n_finite = n_infinite / (1 + (n_infinite - 1) / total_population)

    return int(np.ceil(n_finite))


def time_based_sampling(df, sample_size=100000):
    """
    基于时间的采样，确保时间分布代表性
    """
    if 'created_time' not in df.columns:
        return df.sample(n=sample_size, random_state=42)

    # 确保时间列是datetime类型
    df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')

    # 按月份分层
    df['year_month'] = df['created_time'].dt.to_period('M')

    # 删除时间信息缺失的行
    df_clean = df.dropna(subset=['year_month'])

    if len(df_clean) < sample_size * 0.8:  # 如果太多缺失时间，不用分层
        return df.sample(n=sample_size, random_state=42)

    # 按比例采样
    sampled_df = df_clean.groupby('year_month', group_keys=False).apply(
        lambda x: x.sample(n=int(sample_size * len(x) / len(df_clean)),
                           random_state=42)
    )

    # 如果采样后数量不足，补充随机采样
    if len(sampled_df) < sample_size:
        remaining = sample_size - len(sampled_df)
        additional_samples = df_clean[~df_clean.index.isin(sampled_df.index)].sample(
            n=remaining, random_state=42)
        sampled_df = pd.concat([sampled_df, additional_samples])

    print(f"时间分层采样完成: {len(sampled_df):,} 条")
    return sampled_df


def validate_sampling_representativeness(original_df, sampled_df, metrics=['length', 'word_count']):
    """
    验证采样数据的代表性
    """
    validation_results = {}

    # 基本统计比较
    validation_results['original_size'] = len(original_df)
    validation_results['sampled_size'] = len(sampled_df)
    validation_results['sampling_ratio'] = len(sampled_df) / len(original_df)

    # 评论长度分布比较
    if 'length' in metrics:
        original_length = original_df['comment'].str.len()
        sampled_length = sampled_df['comment'].str.len()

        length_ks_stat, length_ks_p = ks_2samp(original_length, sampled_length)
        validation_results['length_ks_test'] = {
            'statistic': length_ks_stat,
            'p_value': length_ks_p,
            'interpretation': '分布相似' if length_ks_p > 0.05 else '分布有显著差异'
        }

    # 词汇丰富度比较
    if 'word_count' in metrics:
        original_word_count = original_df['comment'].str.split().str.len()
        sampled_word_count = sampled_df['comment'].str.split().str.len()

        word_ks_stat, word_ks_p = ks_2samp(original_word_count, sampled_word_count)
        validation_results['word_count_ks_test'] = {
            'statistic': word_ks_stat,
            'p_value': word_ks_p,
            'interpretation': '分布相似' if word_ks_p > 0.05 else '分布有显著差异'
        }

    # 高频词重叠率
    original_top_words = set(' '.join(original_df['comment'].tolist()).split()[:100])
    sampled_top_words = set(' '.join(sampled_df['comment'].tolist()).split()[:100])
    overlap_ratio = len(original_top_words & sampled_top_words) / 100
    validation_results['top_words_overlap'] = overlap_ratio

    return validation_results


# ==================== 数据加载 ====================
def load_data(file_path):
    """加载并预处理数据"""
    try:
        # 读取所有sheet
        excel_file = pd.ExcelFile(file_path)
        sheets = excel_file.sheet_names

        # 存储所有数据框
        dfs = []

        for sheet_name in sheets:
            print(f"正在读取工作表: {sheet_name}")
            df_sheet = pd.read_excel(file_path, sheet_name=sheet_name)

            # 检查并统一列名
            column_mapping = {
                '评论者id': '评论者ID',
                '评论时间': 'created_time',
                '评论内容': 'comment'
            }
            df_sheet.rename(columns=column_mapping, inplace=True)

            dfs.append(df_sheet)

        # 合并所有数据框
        df = pd.concat(dfs, ignore_index=True)
        print(f"数据加载完成，共{len(df):,}条评论")

        if 'comment' not in df.columns:
            raise ValueError("数据中必须包含'comment'列")

        df['comment'] = df['comment'].astype(str).replace('nan', '')

        if 'created_time' in df.columns:
            df['created_time'] = pd.to_datetime(df['created_time'], errors='coerce')

        print("\n数据样例：")
        print(df[['comment', 'created_time']].head(3) if 'created_time' in df.columns else df[['comment']].head(3))
        return df
    except Exception as e:
        print(f"数据加载失败: {e}")
        exit()


# ==================== 专属词典加载 ====================
def load_custom_dicts(dict_dir='专属领域词典'):
    """加载专属领域词典"""
    if not os.path.exists(dict_dir):
        print(f"警告：未找到词典目录 {dict_dir}")
        return

    dict_files = {
        'suchao': 'BY苏超领域专属词典.txt',
        'douyin': 'BY抖音领域专属词典.txt'
    }

    for dict_type, filename in dict_files.items():
        dict_path = os.path.join(dict_dir, filename)
        if os.path.exists(dict_path):
            try:
                jieba.load_userdict(dict_path)  # 加载词典
                print(f"已加载 {dict_type} 词典: {filename}")
            except Exception as e:
                print(f"加载词典 {filename} 失败: {e}")
        else:
            print(f"警告：未找到词典文件 {filename}")


# ==================== 文本处理 ====================
def chinese_text_processing(df, text_column='comment'):
    """中文文本预处理"""
    jieba.initialize()
    load_custom_dicts()
    jieba.add_word('抖音')
    jieba.add_word(' 州')
    jieba.add_word('川')
    jieba.add_word('0州')
    jieba.add_word('o州')
    jieba.add_word('O州')
    jieba.add_word('吊州')
    jieba.add_word('什么州')
    jieba.add_word('有龙则零')
    jieba.add_word('有龙则0')
    jieba.add_word('苏超')
    jieba.add_word('联赛')
    jieba.add_word('游水韵江苏')
    jieba.add_word('留一夏')
    jieba.add_word('散装')
    jieba.add_word('江海有情')
    jieba.add_word('南通有请')
    jieba.add_word('永劫无间')
    jieba.add_word('dou来看')
    jieba.add_word('打call')
    jieba.add_word('过夏天')
    jieba.add_word('京东')
    jieba.add_word('游江苏')
    jieba.add_word('德比')
    jieba.add_word('君到苏州')
    jieba.add_word('常妹妹')
    jieba.add_word('榜一')
    jieba.add_word('老舜天')
    jieba.add_word('超会玩')
    jieba.add_word('不可辜负')
    jieba.add_word('洪超')
    jieba.add_word('dou来踢球')
    jieba.add_word('dou来足球季')
    jieba.add_word('电竞版')
    jieba.add_word('ok三件套')
    jieba.add_word('13件套')
    jieba.add_word('烟花秀')
    jieba.add_word('为苏超')
    jieba.add_word('万万没想到')
    jieba.add_word('多难忘')
    jieba.add_word('江苏台')
    jieba.add_word('双向奔赴')
    jieba.add_word('深蓝L07')


    stopwords = set()
    if os.path.exists('BY01hit_stopwords.txt'):
        with open('BY01hit_stopwords.txt', 'r', encoding='utf-8') as f:
            stopwords = {line.strip() for line in f if line.strip()}
        print(f"已加载停用词 {len(stopwords):,} 个")
    else:
        print("警告：未找到BY01hit_stopwords.txt文件，将不使用停用词")

    stats = {
        'total_words': 0,
        'valid_words': 0,
        'invalid_words': 0,
        'invalid_categories': {
            'stopwords': 0,
            'single_char': 0,
            'digits': 0,
            'whitespace': 0
        }
    }

    def seg_text(text):
        try:
            words = list(jieba.cut(text.strip()))
            valid_words = []
            for word in words:
                if not word:
                    continue

                stats['total_words'] += 1

                is_stopword = word in stopwords
                is_short = len(word) <= 1
                is_digit = word.isdigit()
                is_space = word.isspace()

                if not (is_stopword or is_short or is_digit or is_space):
                    valid_words.append(word)
                    stats['valid_words'] += 1
                else:
                    stats['invalid_words'] += 1
                    if is_stopword:
                        stats['invalid_categories']['stopwords'] += 1
                    elif is_short:
                        stats['invalid_categories']['single_char'] += 1
                    elif is_digit:
                        stats['invalid_categories']['digits'] += 1
                    elif is_space:
                        stats['invalid_categories']['whitespace'] += 1

            return valid_words
        except Exception as e:
            print(f"分词出错: {str(e)[:100]}...")
            return []

    print("\n开始分词处理...")
    df['segmented'] = df[text_column].apply(seg_text)
    df['segmented_text'] = df['segmented'].apply(lambda x: ' '.join(x))

    empty_comments = df[df['segmented'].str.len() == 0]
    empty_count = len(empty_comments)
    if empty_count > 0:
        print(f"警告：有 {empty_count:,} 条评论分词后为空")
        empty_output = os.path.join(RESULT_DIR, 'empty_comments_samples.xlsx')
        empty_comments.sample(min(20, empty_count)).to_excel(empty_output, index=False)
        print(f"空评论示例已保存至: {empty_output}")

    stats_output = os.path.join(RESULT_DIR, 'word_stats.txt')
    with open(stats_output, 'w', encoding='utf-8') as f:
        f.write("=== 词汇统计结果 ===\n")
        f.write(f"总词汇数: {stats['total_words']:,}\n")
        f.write(f"有效词汇数: {stats['valid_words']:,} ({stats['valid_words'] / max(1, stats['total_words']):.2%})\n")
        f.write(
            f"无效词汇数: {stats['invalid_words']:,} ({stats['invalid_words'] / max(1, stats['total_words']):.2%})\n")
        f.write("\n无效词汇分类:\n")
        for cat, count in stats['invalid_categories'].items():
            f.write(f"{cat:<12}: {count:>6,} ({count / max(1, stats['invalid_words']):.2%})\n")

    invalid_samples = []
    for sample in df.sample(min(100, len(df)))[text_column]:
        words = list(jieba.cut(sample.strip()))
        invalid = [w for w in words if w in stopwords or len(w) <= 1 or w.isdigit() or w.isspace()]
        if invalid:
            invalid_samples.append(f"原文: {sample}\n无效词: {', '.join(invalid)}\n")

    invalid_output = os.path.join(RESULT_DIR, 'invalid_words_samples.txt')
    with open(invalid_output, 'w', encoding='utf-8') as f:
        f.write("=== 无效词汇示例 ===\n")
        f.writelines(invalid_samples[:20])
    print(f"无效词汇示例已保存至: {invalid_output}")

    # ==================== 修改的保存逻辑：每20万条数据存为一个文件 ====================
    print(f"\n开始保存分词结果，数据总量: {len(df):,} 条")

    # 设置每个文件的最大行数
    chunk_size = 200000
    total_rows = len(df)
    num_chunks = (total_rows + chunk_size - 1) // chunk_size  # 向上取整

    print(f"将分割为 {num_chunks} 个文件，每个文件最多 {chunk_size:,} 条数据")

    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, total_rows)
        chunk_df = df.iloc[start_idx:end_idx]

        # 生成文件名
        if num_chunks == 1:
            seg_output = os.path.join(RESULT_DIR, 'segmented_data.xlsx')
        else:
            seg_output = os.path.join(RESULT_DIR, f'segmented_data_part_{i + 1}.xlsx')

        # 保存分块数据
        chunk_df.to_excel(seg_output, index=False)
        print(f"分词结果文件 {i + 1}/{num_chunks} 已保存: {seg_output} (第 {start_idx + 1:,}-{end_idx:,} 条)")

    # 同时保存一个汇总的CSV文件（用于后续分析）
    csv_output = os.path.join(RESULT_DIR, 'segmented_data_full.csv')
    df.to_csv(csv_output, index=False, encoding='utf-8-sig')
    print(f"完整分词结果(CSV格式)已保存至: {csv_output}")

    # 保存一个样本文件（前5万条，用于快速查看）
    sample_output = os.path.join(RESULT_DIR, 'segmented_data_sample.xlsx')
    sample_size = min(50000, len(df))
    df.head(sample_size).to_excel(sample_output, index=False)
    print(f"分词结果样本(前{sample_size:,}行)已保存至: {sample_output}")

    return df, stats


# ==================== 可视化函数 ====================
def generate_wordcloud(text_list):
    text = ' '.join(text_list)
    output_path = os.path.join(RESULT_DIR, 'wordcloud.png')
    try:
        wc = WordCloud(
            font_path=FONT_PATH or 'simhei.ttf',
            width=1200,
            height=800,
            background_color='white',
            max_words=300,
            collocations=False,
            stopwords=None
        )
        wc.generate(text)

        plt.figure(figsize=(15, 10))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"词云图已保存至: {output_path}")
    except Exception as e:
        print(f"生成词云出错: {e}")


def word_frequency_analysis(segmented_texts, top_n=50):
    all_words = [word for text in segmented_texts for word in text]
    word_freq = Counter(all_words).most_common(top_n)

    plt.figure(figsize=(12, 10))
    words, counts = zip(*word_freq)
    plt.barh(words[::-1], counts[::-1], color='#3498db')
    plt.title(f'Top {top_n} 高频词', fontsize=16)
    plt.xlabel('出现频率', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()

    output_img = os.path.join(RESULT_DIR, 'word_frequency.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()

    freq_df = pd.DataFrame(word_freq, columns=['词语', '频率'])
    output_excel = os.path.join(RESULT_DIR, 'word_frequency.xlsx')
    freq_df.to_excel(output_excel, index=False)
    print(f"词频统计结果已保存至: {output_excel}")
    return freq_df


# ==================== 主题建模 ====================
def lda_topic_modeling(segmented_texts, num_topics=5):
    print(f"\n开始LDA主题建模(主题数={num_topics})...")

    dictionary = corpora.Dictionary(segmented_texts)
    corpus = [dictionary.doc2bow(text) for text in segmented_texts]

    lda_model = models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=15,
        random_state=42
    )

    # ========== 修改后的可视化部分 ==========
    try:
        print("\n准备LDA可视化数据...")

        # 方法1：尝试新版API
        try:
            import pyLDAvis.gensim_models as gensimvis
            vis_data = gensimvis.prepare(lda_model, corpus, dictionary, mds='mmds')
            output_html = os.path.join(RESULT_DIR, 'lda_visualization.html')
            pyLDAvis.save_html(vis_data, output_html)
            print(f"LDA可视化(新版)已保存至: {output_html}")

        # 方法2：如果新版失败，尝试旧版API
        except Exception as e_new:
            print(f"新版API失败，尝试旧版API... 错误: {str(e_new)[:100]}")
            import pyLDAvis.gensim
            vis_data = pyLDAvis.gensim.prepare(lda_model, corpus, dictionary, mds='mmds')
            output_html = os.path.join(RESULT_DIR, 'lda_visualization_legacy.html')
            pyLDAvis.save_html(vis_data, output_html)
            print(f"LDA可视化(旧版)已保存至: {output_html}")

    except Exception as e_main:
        print(f"\nLDA可视化最终失败，跳过此部分继续分析...")
        print(f"错误详情: {str(e_main)[:200]}")
        print("\n您可以:")
        print("1. 手动更新库版本: pip install --upgrade pyLDAvis gensim")
        print("2. 检查数据有效性")
        print("3. 继续其他分析步骤")

    # ========== 主题关键词输出保持不变 ==========
    topics_output = os.path.join(RESULT_DIR, 'lda_topics.txt')
    with open(topics_output, 'w', encoding='utf-8') as f:
        f.write("主题关键词:\n")
        for idx, topic in lda_model.print_topics(-1, num_words=10):
            f.write(f"主题 {idx}: {topic}\n")
    print(f"主题关键词已保存至: {topics_output}")

    # 获取主题分布
    topic_dist = []
    for doc in corpus:
        dist = [0] * num_topics
        for topic, prob in lda_model.get_document_topics(doc):
            dist[topic] = prob
        topic_dist.append(dist)

    return {
        'model': lda_model,
        'corpus': corpus,
        'dictionary': dictionary,
        'topic_distribution': np.mean(topic_dist, axis=0).tolist(),  # 各主题平均分布
        'topic_words': {i: [word for word, _ in lda_model.show_topic(i, topn=5)]
                        for i in range(num_topics)}  # 每个主题的前5个关键词
    }


def find_optimal_topic_num(segmented_texts, max_topics=10):
    print("\n开始寻找最佳主题数...")

    dictionary = corpora.Dictionary(segmented_texts)
    corpus = [dictionary.doc2bow(text) for text in segmented_texts]

    perplexities = []
    for n in range(1, max_topics + 1):
        lda = models.LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=n,
            passes=10,
            random_state=42
        )
        perplexity = lda.log_perplexity(corpus)
        perplexities.append(perplexity)
        print(f"主题数: {n}, 困惑度: {perplexity:.3f}")

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_topics + 1), perplexities, marker='o', color='#e74c3c')
    plt.xlabel('主题数量', fontsize=12)
    plt.ylabel('困惑度', fontsize=12)
    plt.title('困惑度随主题数变化', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    output_img = os.path.join(RESULT_DIR, 'perplexity_analysis.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"困惑度分析图已保存至: {output_img}")

    return perplexities


def find_optimal_from_perplexity(perplexities, method='both'):
    """
    基于困惑度自动选择最佳主题数
    method: 'elbow'（肘部法则）, 'min'（最小值）, 或 'both'（两者都计算）
    """
    topics_range = range(1, len(perplexities) + 1)

    results = {}

    if method in ['min', 'both']:
        # 选择困惑度最小的主题数
        min_idx = np.argmin(perplexities)
        results['min_method'] = min_idx + 1
        print(f"最小值法推荐主题数: {results['min_method']} (主题{min_idx + 1}, 困惑度: {perplexities[min_idx]:.3f})")

    if method in ['elbow', 'both']:
        # 肘部法则：选择拐点
        if len(perplexities) > 2:
            # 计算一阶差分
            first_derivative = np.diff(perplexities)

            # 计算二阶差分
            second_derivative = np.diff(first_derivative)

            # 寻找二阶导数的最大值（变化最快的点）
            if len(second_derivative) > 0:
                elbow_point = np.argmax(second_derivative) + 2  # +2 因为两次差分
                results['elbow_method'] = min(elbow_point, len(perplexities))
                print(f"肘部法则推荐主题数: {results['elbow_method']}")
            else:
                results['elbow_method'] = len(perplexities) // 2 + 1
                print(f"肘部法则无法确定，使用默认值: {results['elbow_method']}")
        else:
            results['elbow_method'] = len(perplexities)
            print(f"数据点太少，肘部法则使用最大值: {results['elbow_method']}")

    # 可视化两种方法的结果
    if method == 'both' and 'min_method' in results and 'elbow_method' in results:
        plt.figure(figsize=(12, 8))
        plt.plot(topics_range, perplexities, marker='o', color='#e74c3c', linewidth=2, markersize=8)

        # 标记最小值点
        plt.axvline(x=results['min_method'], color='blue', linestyle='--',
                    label=f'最小值法 (主题{results["min_method"]})')
        plt.plot(results['min_method'], perplexities[results['min_method'] - 1],
                 'bo', markersize=10)

        # 标记肘部点
        plt.axvline(x=results['elbow_method'], color='green', linestyle='--',
                    label=f'肘部法则 (主题{results["elbow_method"]})')
        plt.plot(results['elbow_method'], perplexities[results['elbow_method'] - 1],
                 'go', markersize=10)

        plt.xlabel('主题数量', fontsize=12)
        plt.ylabel('困惑度', fontsize=12)
        plt.title('最佳主题数选择方法比较', fontsize=14)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        output_img = os.path.join(RESULT_DIR, 'optimal_topic_comparison.png')
        plt.savefig(output_img, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"最佳主题数比较图已保存至: {output_img}")

    return results


# ==================== 主题一致性分析（c_v指标）====================
def analyze_topic_coherence_cv(segmented_texts, dictionary, corpus, max_topics=10):
    """仅使用c_v指标分析主题一致性"""
    print("\n开始主题一致性分析(c_v指标)...")

    coherence_scores = []

    for n in tqdm(range(1, max_topics + 1), desc="计算不同主题数的一致性"):
        lda = models.LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=n,
            passes=10,
            random_state=42
        )

        cm = CoherenceModel(
            model=lda,
            texts=segmented_texts,
            dictionary=dictionary,
            coherence='c_v'
        )
        coherence_scores.append(cm.get_coherence())

    # 可视化
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_topics + 1), coherence_scores, marker='o', color='#3498db')
    plt.xlabel('主题数量', fontsize=12)
    plt.ylabel('c_v一致性分数', fontsize=12)
    plt.title('不同主题数下的主题一致性(c_v指标)', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    output_img = os.path.join(RESULT_DIR, 'topic_coherence_cv.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"主题一致性分析图已保存至: {output_img}")

    # 保存数据
    coherence_df = pd.DataFrame({
        'num_topics': range(1, max_topics + 1),
        'c_v_score': coherence_scores
    })
    output_excel = os.path.join(RESULT_DIR, 'topic_coherence_cv.xlsx')
    coherence_df.to_excel(output_excel, index=False)
    print(f"主题一致性分数已保存至: {output_excel}")

    return coherence_df


def calculate_topic_coherence_cv(segmented_texts, dictionary, lda_model):
    """计算c_v一致性分数（整体和各主题）"""
    # 整体一致性
    cm = CoherenceModel(
        model=lda_model,
        texts=segmented_texts,
        dictionary=dictionary,
        coherence='c_v',
        processes=4
    )
    overall_score = cm.get_coherence()

    # 各主题一致性
    per_topic_scores = cm.get_coherence_per_topic()

    return overall_score, per_topic_scores


def visualize_topic_coherence_cv_per_topic(overall_score, per_topic_scores):
    """可视化各主题c_v一致性分数"""
    plt.figure(figsize=(10, 6))

    # 主题分数条形图
    plt.bar(range(len(per_topic_scores)), per_topic_scores, color='#3498db')
    plt.xticks(range(len(per_topic_scores)), [f'Topic {i}' for i in range(len(per_topic_scores))])
    plt.axhline(y=overall_score, color='r', linestyle='--', label=f'Overall: {overall_score:.3f}')

    # 添加分数标签
    for i, score in enumerate(per_topic_scores):
        plt.text(i, score + 0.01, f"{score:.2f}", ha='center')

    plt.xlabel('主题', fontsize=12)
    plt.ylabel('c_v一致性分数', fontsize=12)
    plt.title('各主题一致性分数(c_v指标)', fontsize=14)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()

    output_img = os.path.join(RESULT_DIR, 'topic_coherence_cv_per_topic.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"主题一致性分数图已保存至: {output_img}")


def save_coherence_results(overall_score, per_topic_scores):
    """保存一致性结果"""
    results = {
        'Evaluation Type': ['Overall'] + [f'Topic {i}' for i in range(len(per_topic_scores))],
        'c_v Score': [overall_score] + per_topic_scores,
        'Interpretation': _get_interpretation(overall_score, per_topic_scores)
    }
    df = pd.DataFrame(results)

    output_path = os.path.join(RESULT_DIR, 'topic_coherence_results.csv')
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"主题一致性分析结果已保存至: {output_path}")


def _get_interpretation(overall, topic_scores):
    """生成分数解释"""

    def interpret(score):
        if score >= 0.6:
            return '优秀 (主题高度相关)'
        elif score >= 0.4:
            return '良好 (主题有意义)'
        else:
            return '需改进 (主题需优化)'

    interpretations = [interpret(overall)]
    interpretations.extend([interpret(s) for s in topic_scores])
    return interpretations


# ==================== 主题相关度矩阵计算与可视化 ====================
def calculate_cosine_similarity(lda_model, corpus):
    topic_dist = []
    for doc in corpus:
        dist = [0] * lda_model.num_topics
        for topic, prob in lda_model.get_document_topics(doc):
            dist[topic] = prob
        topic_dist.append(dist)

    topic_matrix = np.array(topic_dist)
    cosine_sim = cosine_similarity(topic_matrix.T)
    return cosine_sim


def calculate_hellinger_distance(lda_model, corpus):
    topic_dist = []
    for doc in corpus:
        dist = [0] * lda_model.num_topics
        for topic, prob in lda_model.get_document_topics(doc):
            dist[topic] = prob
        topic_dist.append(dist)

    topic_matrix = np.array(topic_dist).T
    num_topics = lda_model.num_topics
    hellinger_dist = np.zeros((num_topics, num_topics))
    for i in range(num_topics):
        for j in range(num_topics):
            hellinger_dist[i, j] = hellinger(topic_matrix[i], topic_matrix[j])
    return hellinger_dist


def calculate_jaccard_similarity(lda_model, corpus):
    topic_dist = []
    for doc in corpus:
        dist = [0] * lda_model.num_topics
        for topic, prob in lda_model.get_document_topics(doc):
            dist[topic] = prob
        topic_dist.append(dist)

    topic_matrix = np.array(topic_dist)
    jaccard_sim = 1 - pairwise_distances(topic_matrix.T, metric=jaccard)
    return jaccard_sim


def visualize_similarity_matrix(similarity_matrix, metric_name, lda_model):
    plt.figure(figsize=(20, 8))
    sns.heatmap(similarity_matrix, annot=True, cmap='viridis', fmt='.2f')
    plt.title(f'{metric_name} Similarity Matrix of Topics', fontsize=16)
    plt.xlabel('Topics', fontsize=12)
    plt.ylabel('Topics', fontsize=12)
    plt.xticks(range(lda_model.num_topics), [f'Topic {i}' for i in range(lda_model.num_topics)], rotation=45)
    plt.yticks(range(lda_model.num_topics), [f'Topic {i}' for i in range(lda_model.num_topics)], rotation=0)
    output_img = os.path.join(RESULT_DIR, f'{metric_name.lower()}_similarity_matrix.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"{metric_name}相似度矩阵可视化已保存至: {output_img}")


# ==================== 主题相似度网络 ====================
def create_topic_similarity_network(similarity_matrix, lda_model):
    G = nx.Graph()
    for i in range(lda_model.num_topics):
        G.add_node(f'Topic {i}')

    for i in range(lda_model.num_topics):
        for j in range(i + 1, lda_model.num_topics):
            weight = similarity_matrix[i, j]
            G.add_edge(f'Topic {i}', f'Topic {j}', weight=weight)

    return G


def visualize_topic_similarity_network(G):
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_size=1500, node_color='skyblue', font_size=10, font_weight='bold',
            arrows=False)
    labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)
    plt.title('Topic Similarity Network', fontsize=16)
    output_img = os.path.join(RESULT_DIR, 'topic_similarity_network.png')
    plt.savefig(output_img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"主题相似度网络可视化已保存至: {output_img}")


# ==================== 主题时间演变分析 ====================
def analyze_topic_evolution(df, lda_model, corpus, dictionary, time_column='created_time'):
    """
    分析主题随时间的变化规律
    """
    print("\n开始分析主题时间演变...")

    # 检查是否有时间列
    if time_column not in df.columns:
        print(f"警告：未找到时间列 '{time_column}'，无法进行时间演变分析")
        return None

    # 确保时间列是datetime类型
    df[time_column] = pd.to_datetime(df[time_column], errors='coerce')
    df = df.dropna(subset=[time_column])

    if len(df) == 0:
        print("错误：时间数据全部无效，无法进行时间演变分析")
        return None

    # 按时间段分组（按月、季度、年）
    print("按时间段分组数据...")

    # 创建时间段分组
    df['year'] = df[time_column].dt.year
    df['month'] = df[time_column].dt.month
    df['quarter'] = df[time_column].dt.quarter
    df['year_month'] = df[time_column].dt.to_period('M')
    df['year_quarter'] = df[time_column].dt.to_period('Q')

    # 分析不同时间粒度的主题分布
    time_evolution_results = {}

    # 月度分析
    monthly_evolution = analyze_topic_evolution_by_period(
        df, lda_model, corpus, period_col='year_month',
        period_name='月度'
    )
    time_evolution_results['monthly'] = monthly_evolution

    # 季度分析
    quarterly_evolution = analyze_topic_evolution_by_period(
        df, lda_model, corpus, period_col='year_quarter',
        period_name='季度'
    )
    time_evolution_results['quarterly'] = quarterly_evolution

    # 年度分析
    yearly_evolution = analyze_topic_evolution_by_period(
        df, lda_model, corpus, period_col='year',
        period_name='年度'
    )
    time_evolution_results['yearly'] = yearly_evolution

    # 可视化时间演变
    visualize_topic_evolution(time_evolution_results, lda_model.num_topics)

    # 保存时间演变结果
    save_topic_evolution_results(time_evolution_results)

    return time_evolution_results


def analyze_topic_evolution_by_period(df, lda_model, corpus, period_col, period_name):
    """
    按特定时间段分析主题演变
    """
    print(f"正在进行{period_name}主题演变分析...")

    periods = sorted(df[period_col].unique())
    period_topic_distributions = {}
    period_topic_dominant = {}

    for period in tqdm(periods, desc=f"{period_name}分析"):
        period_mask = df[period_col] == period
        period_indices = df[period_mask].index

        if len(period_indices) == 0:
            continue

        # 获取该时间段内的文档主题分布
        period_corpus = [corpus[i] for i in period_indices if i < len(corpus)]
        if not period_corpus:
            continue

        # 计算该时间段的主题分布
        topic_dist = np.zeros(lda_model.num_topics)
        total_docs = 0

        for doc in period_corpus:
            doc_topics = lda_model.get_document_topics(doc, minimum_probability=0)
            for topic_idx, prob in doc_topics:
                topic_dist[int(topic_idx)] += prob
            total_docs += 1

        if total_docs > 0:
            topic_dist = topic_dist / total_docs  # 平均主题分布
            period_topic_distributions[str(period)] = topic_dist

            # 主导主题
            dominant_topic = np.argmax(topic_dist)
            period_topic_dominant[str(period)] = {
                'dominant_topic': dominant_topic,
                'dominant_prob': topic_dist[dominant_topic],
                'topic_distribution': topic_dist.tolist(),
                'doc_count': total_docs
            }

    return {
        'periods': [str(p) for p in periods],
        'topic_distributions': period_topic_distributions,
        'dominant_topics': period_topic_dominant,
        'period_name': period_name
    }


def visualize_topic_evolution(time_evolution_results, num_topics):
    """
    可视化主题时间演变
    """
    print("生成主题时间演变可视化...")

    for freq, results in time_evolution_results.items():
        if not results['topic_distributions']:
            continue

        # 创建主题演变趋势图
        plt.figure(figsize=(15, 10))

        periods = results['periods']
        topic_data = {f'主题 {i}': [] for i in range(num_topics)}

        for period in periods:
            if period in results['topic_distributions']:
                dist = results['topic_distributions'][period]
                for i in range(num_topics):
                    topic_data[f'主题 {i}'].append(dist[i] if i < len(dist) else 0)
            else:
                for i in range(num_topics):
                    topic_data[f'主题 {i}'].append(0)

        # 绘制堆叠面积图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

        # 堆叠面积图
        x = range(len(periods))
        bottom = np.zeros(len(periods))

        colors = plt.cm.Set3(np.linspace(0, 1, num_topics))

        for i in range(num_topics):
            values = topic_data[f'主题 {i}']
            ax1.fill_between(x, bottom, bottom + values,
                             label=f'主题 {i}', alpha=0.7, color=colors[i])
            bottom += values

        ax1.set_title(f'主题分布{results["period_name"]}演变（堆叠图）', fontsize=16, fontweight='bold')
        ax1.set_ylabel('主题比例', fontsize=12)
        ax1.set_xlabel(f'{results["period_name"]}', fontsize=12)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)

        # 设置x轴标签
        ax1.set_xticks(x)
        ax1.set_xticklabels(periods, rotation=45, ha='right')

        # 折线图 - 显示主要主题变化
        ax2.set_title(f'主要主题{results["period_name"]}变化趋势', fontsize=16, fontweight='bold')

        for i in range(min(num_topics, 8)):  # 最多显示8个主题，避免过于拥挤
            values = topic_data[f'主题 {i}']
            ax2.plot(x, values, marker='o', linewidth=2, label=f'主题 {i}', color=colors[i])

        ax2.set_ylabel('主题比例', fontsize=12)
        ax2.set_xlabel(f'{results["period_name"]}', fontsize=12)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(periods, rotation=45, ha='right')

        plt.tight_layout()

        output_path = os.path.join(RESULT_DIR, f'topic_evolution_{freq}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"{results['period_name']}主题演变图已保存: {output_path}")

        # 生成热力图
        plt.figure(figsize=(12, 8))
        topic_matrix = np.array([topic_data[f'主题 {i}'] for i in range(num_topics)])

        sns.heatmap(topic_matrix,
                    xticklabels=periods,
                    yticklabels=[f'主题 {i}' for i in range(num_topics)],
                    cmap='YlOrRd', annot=False, fmt='.3f')

        plt.title(f'主题分布{results["period_name"]}热力图', fontsize=16, fontweight='bold')
        plt.xlabel(f'{results["period_name"]}', fontsize=12)
        plt.ylabel('主题', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()

        heatmap_path = os.path.join(RESULT_DIR, f'topic_evolution_heatmap_{freq}.png')
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"{results['period_name']}主题热力图已保存: {heatmap_path}")


def save_topic_evolution_results(time_evolution_results):
    """
    保存主题时间演变结果
    """
    print("保存主题时间演变分析结果...")

    # 保存详细数据
    for freq, results in time_evolution_results.items():
        if not results['topic_distributions']:
            continue

        # 创建数据框
        evolution_data = []
        for period in results['periods']:
            if period in results['topic_distributions']:
                row = {'period': period}
                dist = results['topic_distributions'][period]
                for i in range(len(dist)):
                    row[f'topic_{i}'] = dist[i]

                if period in results['dominant_topics']:
                    dominant_info = results['dominant_topics'][period]
                    row['dominant_topic'] = dominant_info['dominant_topic']
                    row['dominant_prob'] = dominant_info['dominant_prob']
                    row['doc_count'] = dominant_info['doc_count']

                evolution_data.append(row)

        df_evolution = pd.DataFrame(evolution_data)

        # 保存Excel
        excel_path = os.path.join(RESULT_DIR, f'topic_evolution_{freq}.xlsx')
        df_evolution.to_excel(excel_path, index=False)
        print(f"{results['period_name']}主题演变数据已保存: {excel_path}")

        # 保存趋势分析
        analyze_topic_trends(df_evolution, freq, results['period_name'])


def analyze_topic_trends(df_evolution, freq, period_name):
    """
    分析主题趋势（增长/下降）
    """
    print(f"分析{period_name}主题趋势...")

    # 计算主题变化趋势
    topic_cols = [col for col in df_evolution.columns if col.startswith('topic_')]

    trends = []
    for topic_col in topic_cols:
        topic_idx = int(topic_col.split('_')[1])
        values = df_evolution[topic_col].values

        if len(values) < 2:
            continue

        # 计算斜率（简单线性回归）
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]

        # 计算变化率
        start_val = values[0]
        end_val = values[-1]
        if start_val > 0:
            change_rate = (end_val - start_val) / start_val
        else:
            change_rate = 0

        # 判断趋势
        if slope > 0.001:
            trend = "上升"
        elif slope < -0.001:
            trend = "下降"
        else:
            trend = "稳定"

        trends.append({
            'topic': f'主题 {topic_idx}',
            'start_proportion': start_val,
            'end_proportion': end_val,
            'slope': slope,
            'change_rate': change_rate,
            'trend': trend,
            'magnitude': abs(slope)  # 变化幅度
        })

    # 排序并保存趋势分析
    trends_df = pd.DataFrame(trends)
    if not trends_df.empty:
        trends_df = trends_df.sort_values('magnitude', ascending=False)

        trends_path = os.path.join(RESULT_DIR, f'topic_trends_analysis_{freq}.xlsx')
        trends_df.to_excel(trends_path, index=False)
        print(f"{period_name}主题趋势分析已保存: {trends_path}")

        # 生成趋势总结报告
        generate_trend_summary(trends_df, period_name)


def generate_trend_summary(trends_df, period_name):
    """
    生成主题趋势总结报告
    """
    summary_path = os.path.join(RESULT_DIR, f'topic_trends_summary_{period_name}.txt')

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"=== {period_name}主题趋势分析总结 ===\n\n")

        # 上升趋势的主题
        rising_topics = trends_df[trends_df['trend'] == '上升']
        if not rising_topics.empty:
            f.write("【上升趋势主题】\n")
            for _, topic in rising_topics.iterrows():
                f.write(f"- {topic['topic']}: 变化率 {topic['change_rate']:.2%}, 斜率 {topic['slope']:.4f}\n")
            f.write("\n")

        # 下降趋势的主题
        falling_topics = trends_df[trends_df['trend'] == '下降']
        if not falling_topics.empty:
            f.write("【下降趋势主题】\n")
            for _, topic in falling_topics.iterrows():
                f.write(f"- {topic['topic']}: 变化率 {topic['change_rate']:.2%}, 斜率 {topic['slope']:.4f}\n")
            f.write("\n")

        # 变化最显著的主题
        if not trends_df.empty:
            most_changing = trends_df.iloc[0]
            f.write(f"【变化最显著的主题】\n")
            f.write(f"- {most_changing['topic']}: {most_changing['trend']}趋势\n")
            f.write(f"- 变化幅度: {most_changing['magnitude']:.4f}\n")
            f.write(f"- 起始比例: {most_changing['start_proportion']:.3f}\n")
            f.write(f"- 结束比例: {most_changing['end_proportion']:.3f}\n")

    print(f"{period_name}主题趋势总结已保存: {summary_path}")


# ==================== 模块化分析函数 ====================
def run_data_loading_and_sampling():
    """步骤1: 数据加载和采样"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'data_loaded_and_sampled':
        print("跳过数据加载和采样步骤，使用检查点数据")
        return checkpoint['data']['df_full'], checkpoint['data']['df_sampled'], checkpoint['data']['sampling_info']

    data_file = '111抖音评论整理合集-3时间格式统一后和合并三方主体.xlsx'
    if not os.path.exists(data_file):
        print(f"错误：未找到数据文件 {data_file}")
        print(f"当前目录内容: {os.listdir()}")
        exit()

    # 加载完整数据
    df_full = load_data(data_file)
    original_size = len(df_full)
    print(f"原始数据总量: {original_size:,} 条")

    # 采样配置
    print("\n学术采样配置:")
    print("基于统计学原理和主题建模需求，推荐采样大小:")
    print("1. 基础分析: 50,000条")
    print("2. 标准分析: 100,000条")
    print("3. 全面分析: 150,000条")

    sample_option = input("请选择采样大小 (1/2/3, 推荐2): ").strip() or "2"
    sample_sizes = {"1": 50000, "2": 100000, "3": 150000}
    sample_size = sample_sizes.get(sample_option, 100000)

    sampling_method = input("采样方法 (1-简单随机, 2-时间分层采样, 推荐2): ").strip() or "2"

    # 执行采样
    if original_size <= sample_size:
        df_sampled = df_full.copy()
        print("数据量小于采样大小，使用全部数据")
        sampling_method_used = "full_data"
    else:
        if sampling_method == "2":
            df_sampled = time_based_sampling(df_full, sample_size)
            sampling_method_used = "time_stratified"
        else:
            df_sampled = df_full.sample(n=sample_size, random_state=42)
            sampling_method_used = "simple_random"
        print(f"采样完成: {len(df_sampled):,} 条")

        # 采样验证
        print("进行采样代表性验证...")
        validation = validate_sampling_representativeness(df_full, df_sampled)

        # 保存验证结果
        validation_file = os.path.join(RESULT_DIR, 'sampling_validation.json')
        with open(validation_file, 'w', encoding='utf-8') as f:
            json.dump(validation, f, ensure_ascii=False, indent=2)
        print(f"采样验证结果已保存: {validation_file}")

        # 显示关键验证指标
        print(f"\n采样代表性验证:")
        print(f"- 采样比例: {validation['sampling_ratio']:.2%}")
        if 'length_ks_test' in validation:
            print(f"- 长度分布检验 p值: {validation['length_ks_test']['p_value']:.4f}")
            print(f"- 长度分布: {validation['length_ks_test']['interpretation']}")
        print(f"- 高频词重叠率: {validation['top_words_overlap']:.2%}")

    # 保存采样信息（用于论文方法部分）
    sampling_info = {
        'original_population_size': original_size,
        'sample_size': len(df_sampled),
        'sampling_ratio': len(df_sampled) / original_size,
        'sampling_method': sampling_method_used,
        'sampling_criteria': 'time-based stratification' if sampling_method == "2" else 'pure random',
        'random_seed': 42,
        'statistical_basis': {
            'confidence_level': 0.95,
            'margin_of_error': 0.03,
            'min_statistical_sample': calculate_academic_sample_size(original_size)
        }
    }

    info_file = os.path.join(RESULT_DIR, 'academic_sampling_info.json')
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(sampling_info, f, ensure_ascii=False, indent=2)
    print(f"学术采样信息已保存: {info_file}")

    save_checkpoint('data_loaded_and_sampled', {
        'df_full': df_full,
        'df_sampled': df_sampled,
        'sampling_info': sampling_info
    })
    return df_full, df_sampled, sampling_info


def run_text_processing(df):
    """步骤2: 文本处理"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'text_processed':
        print("跳过分词处理步骤，使用检查点数据")
        return checkpoint['data']['df'], checkpoint['data']['stats']

    print("\n开始文本处理及词汇统计...")
    df, word_stats = chinese_text_processing(df)

    # 显示统计结果
    print("\n" + "=" * 60)
    print("【核心统计结果】")
    print(f"总评论数: {len(df):,}")
    print(f"空分词评论: {len(df[df['segmented'].str.len() == 0]):,}")
    print(f"总词汇数: {word_stats['total_words']:,}")
    print(
        f"有效词汇: {word_stats['valid_words']:,} ({word_stats['valid_words'] / max(1, word_stats['total_words']):.1%})")
    print(
        f"无效词汇: {word_stats['invalid_words']:,} ({word_stats['invalid_words'] / max(1, word_stats['total_words']):.1%})")
    print("=" * 60 + "\n")

    save_checkpoint('text_processed', {'df': df, 'stats': word_stats})
    return df, word_stats


def run_basic_analysis(df):
    """步骤3: 基础分析"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'basic_analysis_completed':
        print("跳过基础分析步骤")
        return checkpoint['data']['word_freq'], checkpoint['data']['perplexities']

    print("开始基础分析...")
    generate_wordcloud(df['segmented_text'].tolist())
    word_freq = word_frequency_analysis(df['segmented'])
    perplexities = find_optimal_topic_num(df['segmented'], max_topics=10)

    save_checkpoint('basic_analysis_completed', {
        'word_freq': word_freq,
        'perplexities': perplexities
    })
    return word_freq, perplexities


def run_coherence_analysis(df):
    """步骤4: 一致性分析"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'coherence_analysis_completed':
        print("跳过一致性分析步骤")
        return checkpoint['data']['coherence_df']

    print("开始主题一致性分析...")
    dictionary = corpora.Dictionary(df['segmented'])
    corpus = [dictionary.doc2bow(text) for text in df['segmented']]
    coherence_df = analyze_topic_coherence_cv(df['segmented'], dictionary, corpus, max_topics=10)

    save_checkpoint('coherence_analysis_completed', {
        'coherence_df': coherence_df,
        'dictionary': dictionary,
        'corpus': corpus
    })
    return coherence_df


def run_lda_modeling(df, topic_num):
    """步骤5: LDA建模"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'lda_modeling_completed':
        print("跳过LDA建模步骤")
        return checkpoint['data']['lda_results']

    print(f"开始LDA主题建模(主题数={topic_num})...")
    lda_results = lda_topic_modeling(df['segmented'], num_topics=topic_num)

    save_checkpoint('lda_modeling_completed', {
        'lda_results': lda_results,
        'topic_num': topic_num
    })
    return lda_results


def run_coherence_evaluation(df, lda_results):
    """步骤6: 一致性评估"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'coherence_evaluation_completed':
        print("跳过一致性评估步骤")
        return checkpoint['data']['overall_score'], checkpoint['data']['per_topic_scores']

    print("开始主题一致性评估...")
    overall_score, per_topic_scores = calculate_topic_coherence_cv(
        df['segmented'], lda_results['dictionary'], lda_results['model']
    )

    print(f"\n整体c_v一致性分数: {overall_score:.4f}")
    for i, score in enumerate(per_topic_scores):
        print(f"主题 {i} c_v一致性分数: {score:.4f}")

    visualize_topic_coherence_cv_per_topic(overall_score, per_topic_scores)
    save_coherence_results(overall_score, per_topic_scores)

    save_checkpoint('coherence_evaluation_completed', {
        'overall_score': overall_score,
        'per_topic_scores': per_topic_scores
    })
    return overall_score, per_topic_scores


def run_similarity_analysis(lda_results):
    """步骤7: 相似度分析"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'similarity_analysis_completed':
        print("跳过相似度分析步骤")
        return

    print("开始主题相似度分析...")
    lda_model = lda_results['model']
    corpus = lda_results['corpus']

    # 计算和可视化主题相关度矩阵
    cosine_sim = calculate_cosine_similarity(lda_model, corpus)
    visualize_similarity_matrix(cosine_sim, 'Cosine', lda_model)

    hellinger_dist = calculate_hellinger_distance(lda_model, corpus)
    visualize_similarity_matrix(hellinger_dist, 'Hellinger', lda_model)

    jaccard_sim = calculate_jaccard_similarity(lda_model, corpus)
    visualize_similarity_matrix(jaccard_sim, 'Jaccard', lda_model)

    # 创建和可视化主题相似度网络
    G = create_topic_similarity_network(cosine_sim, lda_model)
    visualize_topic_similarity_network(G)

    save_checkpoint('similarity_analysis_completed', {})


def run_topic_evolution_analysis(df, lda_results):
    """步骤8: 主题时间演变分析"""
    checkpoint = load_checkpoint()
    if checkpoint and checkpoint['step'] == 'topic_evolution_completed':
        print("跳过主题时间演变分析步骤")
        return checkpoint['data']['evolution_results']

    print("开始主题时间演变分析...")

    evolution_results = analyze_topic_evolution(
        df,
        lda_results['model'],
        lda_results['corpus'],
        lda_results['dictionary']
    )

    if evolution_results:
        save_checkpoint('topic_evolution_completed', {
            'evolution_results': evolution_results
        })
    else:
        print("主题时间演变分析未完成（缺少时间数据）")

    return evolution_results


# ==================== 主函数 ====================
def main():
    print("=" * 60)
    print("抖音-三方主体-主题建模分析系统 - 学术采样版")
    print("=" * 60)

    # 初始化结果目录
    if os.path.exists(RESULT_DIR):
        print(f"清空现有结果目录: {RESULT_DIR}")
        shutil.rmtree(RESULT_DIR)
    os.makedirs(RESULT_DIR, exist_ok=True)

    # 询问是否从检查点恢复
    if os.path.exists(CHECKPOINT_DIR):
        response = input("检测到之前的运行进度，是否从检查点恢复？(y/n): ")
        if response.lower() != 'y':
            clear_checkpoints()

    try:
        # 步骤1: 数据加载和采样
        df_full, df_sampled, sampling_info = run_data_loading_and_sampling()

        # 使用采样数据进行后续分析
        df = df_sampled

        # 步骤2: 文本处理
        df, word_stats = run_text_processing(df)

        # 步骤3: 基础分析
        word_freq, perplexities = run_basic_analysis(df)

        # 步骤4: 一致性分析
        coherence_df = run_coherence_analysis(df)

        # 自动主题数选择
        print("\n开始自动主题数选择...")
        optimal_results = find_optimal_from_perplexity(perplexities, method='both')

        # 让用户选择使用哪种方法
        if 'min_method' in optimal_results and 'elbow_method' in optimal_results:
            print(f"\n两种自动选择方法的结果:")
            print(f"1. 最小值法: {optimal_results['min_method']} 个主题")
            print(f"2. 肘部法则: {optimal_results['elbow_method']} 个主题")

            method_choice = input("请选择使用哪种方法的结果 (1/2): ").strip()
            if method_choice == "1":
                topic_num = optimal_results['min_method']
                print(f"使用最小值法推荐的主题数: {topic_num}")
            else:
                topic_num = optimal_results['elbow_method']
                print(f"使用肘部法则推荐的主题数: {topic_num}")
        else:
            # 如果只有一种方法可用
            available_method = list(optimal_results.keys())[0]
            topic_num = optimal_results[available_method]
            print(f"使用{available_method}推荐的主题数: {topic_num}")

        # 步骤5: LDA建模
        lda_results = run_lda_modeling(df, topic_num)

        # 步骤6: 一致性评估
        overall_score, per_topic_scores = run_coherence_evaluation(df, lda_results)

        # 步骤7: 相似度分析
        run_similarity_analysis(lda_results)

        # 步骤8: 主题时间演变分析（新增）
        evolution_results = run_topic_evolution_analysis(df, lda_results)

        print("\n" + "=" * 60)
        print("分析完成！符合学术规范的完整结果已保存")
        print(f"原始数据: {sampling_info['original_population_size']:,} 条")
        print(f"分析样本: {sampling_info['sample_size']:,} 条")
        print(f"采样比例: {sampling_info['sampling_ratio']:.2%}")
        print(f"使用主题数: {topic_num} 个")
        print(f"整体一致性分数: {overall_score:.4f}")
        if evolution_results:
            print("主题时间演变分析: 已完成")
        else:
            print("主题时间演变分析: 未执行（缺少时间数据）")
        print("=" * 60)

        # 清除检查点
        clear_checkpoints()

    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        print("当前进度已保存，下次运行可以从检查点恢复")
        print(f"检查点位置: {CHECKPOINT_DIR}")
    except Exception as e:
        print(f"\n\n程序运行出错: {e}")
        print("当前进度已保存，修复问题后可以从检查点恢复")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()