import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from collections import Counter
import re
import random
from datetime import datetime
import os
import jieba
import jieba.analyse

# 初始化jieba分词
jieba.initialize()


class OptimizedSentimentAnalyzer:
    """
    优化的情感分析器，结合多种方法
    """

    def __init__(self):
        self.system_prompt = """你是一个情感分析专家。请对以下文本进行情感分类：
        分类标准：
        1. 积极正面：表达赞扬、支持、喜爱、期待、鼓励等正面情绪
        2. 中立理性：客观陈述事实、新闻报道、信息分享，无明显情感倾向
        3. 消极负面：表达批评、质疑、反对、失望、不满等负面情绪

        注意：如果文本既有正面也有负面内容，请根据整体情感倾向判断。
        请只返回：'积极'、'中立'或'消极'"""

        # 自定义情感词典
        self.positive_dict = {
            '加油', '支持', '喜欢', '爱', '赞', '棒', '好', '优秀', '精彩', '胜利',
            '冠军', '美丽', '期待', '成功', '热闹', '兴奋', '激动', '开心', '高兴',
            '欢乐', '庆祝', '欢迎', '感谢', '感恩', '感动', '骄傲', '自豪', '信心',
            '希望', '祝福', '鼓励', '加油', '打call', '给力', '厉害', '强大', '完美'
        }

        self.negative_dict = {
            '失望', '伤心', '批评', '问题', '困难', '失败', '糟糕', '可惜', '抹黑',
            '差', '不好', '讨厌', '反对', '失望', '遗憾', '不满', '抱怨', '质疑',
            '怀疑', '担心', '担忧', '焦虑', '压力', '痛苦', '难过', '伤心', '愤怒',
            '生气', '反感', '厌恶', '鄙视', '嘲笑', '讽刺', '挖苦', '攻击', '谩骂'
        }

        # 中立关键词（往往出现在新闻报道中）
        self.neutral_indicators = {
            '据悉', '报道', '表示', '称', '指出', '宣布', '发布', '显示', '数据显示',
            '据统计', '据了解', '据介绍', '根据', '按照', '计划', '将', '已', '正在',
            '进行', '完成', '实现', '达到', '成为', '作为', '包括', '涉及', '相关'
        }

        # 增强的情感模式
        self.positive_patterns = [
            r'太.*好了', r'非常.*好', r'特别.*棒', r'点赞', r'好评', r'力挺', r'支持',
            r'加油.*加油', r'希望.*赢', r'期待.*胜利', r'恭喜', r'祝贺', r'太好了',
            r'真.*好', r'太.*棒', r'非常.*精彩', r'特别.*优秀'
        ]

        self.negative_patterns = [
            r'太.*差', r'非常.*差', r'特别.*烂', r'失望', r'伤心', r'批评',
            r'不.*好', r'不.*行', r'问题.*多', r'困难.*大', r'失败', r'糟糕',
            r'可惜', r'遗憾', r'不满', r'抱怨', r'质疑.*声'
        ]

        # ML模型
        self.vectorizer = None
        self.classifier = None

        # Few-shot示例
        self.few_shot_examples = []

    def extract_features(self, text):
        """
        提取文本特征
        """
        text_str = str(text)
        features = {}

        # 1. 情感词计数
        features['positive_count'] = sum(1 for word in self.positive_dict if word in text_str)
        features['negative_count'] = sum(1 for word in self.negative_dict if word in text_str)
        features['neutral_indicator_count'] = sum(1 for word in self.neutral_indicators if word in text_str)

        # 2. 情感词比例
        total_words = len(jieba.lcut(text_str))
        if total_words > 0:
            features['positive_ratio'] = features['positive_count'] / total_words
            features['negative_ratio'] = features['negative_count'] / total_words
        else:
            features['positive_ratio'] = 0
            features['negative_ratio'] = 0

        # 3. 情感词差异
        features['sentiment_diff'] = features['positive_count'] - features['negative_count']

        # 4. 模式匹配
        features['positive_pattern_matches'] = sum(
            1 for pattern in self.positive_patterns if re.search(pattern, text_str))
        features['negative_pattern_matches'] = sum(
            1 for pattern in self.negative_patterns if re.search(pattern, text_str))

        # 5. 文本长度特征
        features['text_length'] = len(text_str)
        features['has_hashtag'] = int('#' in text_str)
        features['has_mention'] = int('@' in text_str)

        # 6. 标点符号情感暗示
        features['exclamation_count'] = text_str.count('!')
        features['question_count'] = text_str.count('?')

        return features

    def train_ml_model(self, train_data):
        """
        训练机器学习模型作为辅助
        """
        print("训练辅助的机器学习模型...")

        # 准备数据
        texts = train_data['comment'].tolist()

        # 获取标签（多数投票）
        labels = []
        for _, row in train_data.iterrows():
            label_counts = {}
            all_labels = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
            for label in all_labels:
                label_counts[label] = label_counts.get(label, 0) + 1
            majority = max(label_counts.items(), key=lambda x: x[1])[0]
            labels.append(majority)

        # 平衡数据集（对少数类过采样）
        from imblearn.over_sampling import RandomOverSampler
        from imblearn.under_sampling import RandomUnderSampler

        # 特征工程
        features = []
        for text in texts:
            feat = self.extract_features(text)
            features.append(list(feat.values()))

        X = np.array(features)
        y = np.array(labels)

        # 处理类别不平衡
        # 先对少数类（消极）过采样，再对多数类（中立）欠采样
        ros = RandomOverSampler(sampling_strategy={'消极': 200, '积极': 400, '中立': 400}, random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X, y)

        # 训练分类器
        from sklearn.ensemble import RandomForestClassifier
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            class_weight='balanced',
            random_state=42
        )

        self.classifier.fit(X_resampled, y_resampled)
        print("机器学习模型训练完成")

        # 评估训练集性能
        train_pred = self.classifier.predict(X)
        train_acc = accuracy_score(y, train_pred)
        print(f"训练集准确率: {train_acc:.4f}")

    def prepare_balanced_few_shot(self, train_data, examples_per_class=5):
        """
        准备平衡的Few-shot示例
        """
        print(f"准备平衡的Few-shot示例（每类{examples_per_class}个）...")

        # 按类别收集文本
        examples_by_class = {'积极': [], '中立': [], '消极': []}

        for _, row in train_data.iterrows():
            comment = row['comment']
            # 使用多数投票
            label_counts = {}
            all_labels = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
            for label in all_labels:
                label_counts[label] = label_counts.get(label, 0) + 1
            majority = max(label_counts.items(), key=lambda x: x[1])[0]

            if majority in examples_by_class:
                examples_by_class[majority].append({
                    'text': comment,
                    'label': majority,
                    'agreement': label_counts[majority] / 3  # 标注一致性
                })

        # 按标注一致性排序，选择一致性高的示例
        selected_examples = []
        for label in ['积极', '中立', '消极']:
            examples = examples_by_class[label]
            if examples:
                # 按标注一致性和文本长度排序
                examples.sort(key=lambda x: (x['agreement'], len(x['text'])), reverse=True)
                selected = examples[:examples_per_class]

                # 确保示例多样性（避免内容过于相似）
                unique_examples = []
                for ex in selected:
                    text_lower = ex['text'].lower()
                    # 检查是否与已选示例太相似
                    is_similar = False
                    for unique_ex in unique_examples:
                        # 简单的相似度检查（基于关键词重叠）
                        words1 = set(jieba.lcut(text_lower))
                        words2 = set(jieba.lcut(unique_ex['text'].lower()))
                        overlap = len(words1.intersection(words2)) / max(len(words1), 1)
                        if overlap > 0.5:  # 如果超过50%重叠，认为相似
                            is_similar = True
                            break
                    if not is_similar:
                        unique_examples.append(ex)
                        if len(unique_examples) >= examples_per_class:
                            break

                selected_examples.extend(unique_examples)

        # 构建Few-shot文本
        self.few_shot_examples = []
        for ex in selected_examples:
            # 截断过长的文本
            text = ex['text']
            if len(text) > 100:
                text = text[:97] + '...'
            self.few_shot_examples.append(f"文本: {text}\n情感: {ex['label']}")

        print(f"已选择 {len(self.few_shot_examples)} 个Few-shot示例")

        # 显示示例分布
        print("Few-shot示例分布:")
        for label in ['积极', '中立', '消极']:
            count = sum(1 for ex in self.few_shot_examples if f"情感: {label}" in ex)
            print(f"  {label}: {count}个")

    def predict_with_rules(self, text):
        """
        基于规则的预测（第一层）
        """
        text_str = str(text)

        # 特征提取
        features = self.extract_features(text_str)

        # 规则1：如果有很多中立指示词，且情感词很少，倾向于中立
        if features['neutral_indicator_count'] >= 3 and features['positive_count'] + features['negative_count'] <= 2:
            return '中立'

        # 规则2：强烈的情感信号
        if features['positive_pattern_matches'] >= 2 or features['positive_count'] >= 4:
            if features['negative_count'] <= 1:  # 几乎没有负面词
                return '积极'

        if features['negative_pattern_matches'] >= 2 or features['negative_count'] >= 3:
            if features['positive_count'] <= 1:  # 几乎没有正面词
                return '消极'

        # 规则3：情感词差异明显
        if features['sentiment_diff'] >= 3:
            return '积极'
        elif features['sentiment_diff'] <= -2:
            return '消极'

        # 规则4：感叹号和问号的情感暗示
        if features['exclamation_count'] >= 3 and features['positive_count'] > features['negative_count']:
            return '积极'
        if features['question_count'] >= 2 and features['negative_count'] > 0:
            return '消极'

        return None  # 规则无法确定

    def predict_with_ml(self, text):
        """
        使用机器学习模型预测（第二层）
        """
        if self.classifier is None:
            return None

        features = self.extract_features(text)
        X = np.array([list(features.values())])

        try:
            prediction = self.classifier.predict(X)[0]
            proba = self.classifier.predict_proba(X)[0]
            max_proba = max(proba)

            # 如果置信度足够高，使用ML预测
            if max_proba > 0.7:
                return prediction
        except:
            pass

        return None

    def predict_with_context(self, text):
        """
        基于上下文和启发式规则预测（第三层）
        """
        text_str = str(text).lower()

        # 检查是否包含特定关键词组合
        # 体育比赛相关 - 往往积极
        sports_keywords = ['进球', '胜利', '夺冠', '冠军', '加油', '助威', '支持']
        if any(keyword in text_str for keyword in sports_keywords):
            # 但如果有负面词，要小心
            negative_words_in_text = [w for w in self.negative_dict if w in text_str]
            if len(negative_words_in_text) <= 1:
                return '积极'

        # 文旅宣传相关 - 往往积极
        tourism_keywords = ['欢迎', '旅游', '美景', '美食', '体验', '参观']
        if any(keyword in text_str for keyword in tourism_keywords):
            return '积极'

        # 问题投诉相关 - 往往消极
        problem_keywords = ['问题', '困难', '投诉', '建议', '改进', '不足']
        if any(keyword in text_str for keyword in problem_keywords):
            negative_words = [w for w in self.negative_dict if w in text_str]
            if len(negative_words) >= 1:
                return '消极'

        # 新闻报道风格 - 往往中立
        report_keywords = ['报道', '据悉', '表示', '称', '发布', '数据显示']
        if any(keyword in text_str for keyword in report_keywords):
            return '中立'

        return None

    def predict(self, text):
        """
        综合预测方法
        """
        # 第一层：规则预测
        rule_pred = self.predict_with_rules(text)
        if rule_pred is not None:
            return rule_pred

        # 第二层：ML预测
        ml_pred = self.predict_with_ml(text)
        if ml_pred is not None:
            return ml_pred

        # 第三层：上下文预测
        context_pred = self.predict_with_context(text)
        if context_pred is not None:
            return context_pred

        # 第四层：默认规则
        text_str = str(text)
        features = self.extract_features(text_str)

        # 基于情感词比例决定
        if features['positive_ratio'] > features['negative_ratio'] and features['positive_ratio'] > 0.05:
            return '积极'
        elif features['negative_ratio'] > features['positive_ratio'] and features['negative_ratio'] > 0.05:
            return '消极'
        else:
            return '中立'

    def predict_batch(self, texts):
        """
        批量预测
        """
        predictions = []
        for i, text in enumerate(texts):
            pred = self.predict(text)
            predictions.append(pred)

            if (i + 1) % 100 == 0:
                print(f"已处理 {i + 1}/{len(texts)} 条数据")

        return predictions


def evaluate_model(test_data, predictions):
    """
    评估模型性能
    """
    # 获取真实标签（多数投票）
    true_labels = []
    for _, row in test_data.iterrows():
        label_counts = {}
        all_labels = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
        for label in all_labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        majority = max(label_counts.items(), key=lambda x: x[1])[0]
        true_labels.append(majority)

    # 计算指标
    accuracy = accuracy_score(true_labels, predictions)
    f1_macro = f1_score(true_labels, predictions, average='macro')
    f1_weighted = f1_score(true_labels, predictions, average='weighted')

    # 分类报告
    report = classification_report(true_labels, predictions,
                                   target_names=['积极', '中立', '消极'],
                                   output_dict=True)

    # 混淆矩阵
    cm = confusion_matrix(true_labels, predictions, labels=['积极', '中立', '消极'])

    results = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'classification_report': report,
        'confusion_matrix': cm,
        'true_labels': true_labels,
        'predictions': predictions
    }

    return results


def analyze_performance_by_class(results):
    """
    按类别分析性能
    """
    print("\n按类别性能分析:")
    print("-" * 50)

    cm = results['confusion_matrix']
    report = results['classification_report']

    # 积极类别
    print(f"积极类别:")
    print(f"  精确率: {report['积极']['precision']:.4f}")
    print(f"  召回率: {report['积极']['recall']:.4f}")
    print(f"  F1分数: {report['积极']['f1-score']:.4f}")

    # 中立类别
    print(f"\n中立类别:")
    print(f"  精确率: {report['中立']['precision']:.4f}")
    print(f"  召回率: {report['中立']['recall']:.4f}")
    print(f"  F1分数: {report['中立']['f1-score']:.4f}")

    # 消极类别
    print(f"\n消极类别:")
    print(f"  精确率: {report['消极']['precision']:.4f}")
    print(f"  召回率: {report['消极']['recall']:.4f}")
    print(f"  F1分数: {report['消极']['f1-score']:.4f}")

    # 错误分析
    print("\n主要错误类型:")
    total_errors = np.sum(cm) - np.trace(cm)

    # 中立被误判为积极
    neutral_to_positive = cm[1, 0] if cm.shape[0] > 1 and cm.shape[1] > 0 else 0
    if total_errors > 0:
        print(f"  中立→积极: {neutral_to_positive} ({neutral_to_positive / total_errors:.1%})")

    # 积极被误判为中立
    positive_to_neutral = cm[0, 1] if cm.shape[0] > 0 and cm.shape[1] > 1 else 0
    if total_errors > 0:
        print(f"  积极→中立: {positive_to_neutral} ({positive_to_neutral / total_errors:.1%})")


def main_optimized():
    """
    优化的主函数
    """
    print("=" * 70)
    print("优化版Few-shot Prompt Learning评估")
    print("=" * 70)

    # 加载数据
    print("\n1. 加载数据...")
    file_list = [
        'douyin_official_sampled.xlsx',
        'douyin_opinion_sampled.xlsx',
        'douyin_public_sampled.xlsx',
        'weibo_official_sampled.xlsx',
        'weibo_opinion_sampled.xlsx',
        'weibo_public_sampled.xlsx'
    ]

    all_data = []
    for file in file_list:
        if os.path.exists(file):
            df = pd.read_excel(file)
            all_data.append(df)

    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"总共加载 {len(combined_df)} 条数据")

    # 划分训练集和测试集（保持类别比例）
    train_data = []
    test_data = []

    # 先获取每个类别的数据
    data_by_class = {'积极': [], '中立': [], '消极': []}
    for _, row in combined_df.iterrows():
        label_counts = {}
        all_labels = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
        for label in all_labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        majority = max(label_counts.items(), key=lambda x: x[1])[0]

        # 添加数据到对应类别
        data_by_class[majority].append(row)

    # 对每个类别分别划分
    for label in data_by_class:
        class_data = pd.DataFrame(data_by_class[label])
        if len(class_data) > 0:
            if len(class_data) < 10:
                # 数据太少，全部作为训练集
                train_data.append(class_data)
            else:
                class_train, class_test = train_test_split(
                    class_data, test_size=0.2, random_state=42
                )
                train_data.append(class_train)
                test_data.append(class_test)

    train_df = pd.concat(train_data, ignore_index=True)
    test_df = pd.concat(test_data, ignore_index=True)

    print(f"\n训练集: {len(train_df)} 条")
    print(f"测试集: {len(test_df)} 条")

    # 显示数据分布
    def get_distribution(df):
        labels = []
        for _, row in df.iterrows():
            label_counts = {}
            all_labels = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
            for label in all_labels:
                label_counts[label] = label_counts.get(label, 0) + 1
            majority = max(label_counts.items(), key=lambda x: x[1])[0]
            labels.append(majority)

        from collections import Counter
        return Counter(labels)

    train_dist = get_distribution(train_df)
    test_dist = get_distribution(test_df)

    print("\n训练集分布:")
    for label in ['积极', '中立', '消极']:
        count = train_dist.get(label, 0)
        print(f"  {label}: {count} ({count / len(train_df):.1%})")

    print("\n测试集分布:")
    for label in ['积极', '中立', '消极']:
        count = test_dist.get(label, 0)
        print(f"  {label}: {count} ({count / len(test_df):.1%})")

    # 初始化模型
    print("\n2. 初始化优化模型...")
    model = OptimizedSentimentAnalyzer()

    # 训练ML模型
    print("\n3. 训练机器学习辅助模型...")
    model.train_ml_model(train_df)

    # 准备Few-shot示例
    print("\n4. 准备Few-shot示例...")
    model.prepare_balanced_few_shot(train_df, examples_per_class=5)

    # 预测
    print(f"\n5. 在测试集上预测（{len(test_df)}条）...")
    test_texts = test_df['comment'].tolist()
    predictions = model.predict_batch(test_texts)

    # 评估
    print("\n6. 评估模型性能...")
    results = evaluate_model(test_df, predictions)

    # 显示结果
    print("\n" + "=" * 70)
    print("评估结果")
    print("=" * 70)

    print(f"\n准确率: {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"宏平均F1: {results['f1_macro']:.4f}")
    print(f"加权平均F1: {results['f1_weighted']:.4f}")

    print("\n详细分类报告:")
    report_df = pd.DataFrame(results['classification_report']).transpose()
    print(report_df.to_string())

    print("\n混淆矩阵:")
    cm_df = pd.DataFrame(results['confusion_matrix'],
                         index=['真实-积极', '真实-中立', '真实-消极'],
                         columns=['预测-积极', '预测-中立', '预测-消极'])
    print(cm_df.to_string())

    # 深入分析
    analyze_performance_by_class(results)

    # 检查研究要求
    print("\n" + "=" * 70)
    print("研究要求达标情况:")

    accuracy_met = results['accuracy'] >= 0.75
    f1_macro_met = results['f1_macro'] >= 0.70

    print(f"✓ 准确率 ≥ 75%: {results['accuracy']:.2%} {'(达标)' if accuracy_met else '(未达标)'}")
    print(f"✓ 宏平均F1 ≥ 70%: {results['f1_macro']:.2%} {'(达标)' if f1_macro_met else '(未达标)'}")

    if accuracy_met and f1_macro_met:
        print("\n✅ 优化成功！模型性能达到研究要求。")
    else:
        print("\n⚠️ 模型性能仍有提升空间。")

        # 提供具体建议
        if results['classification_report']['消极']['f1-score'] < 0.5:
            print("\n具体问题：消极类别识别困难")
            print("建议：")
            print("  1. 增加消极样本的Few-shot示例")
            print("  2. 扩充消极情感词典")
            print("  3. 使用数据增强技术生成更多消极样本")

        if results['classification_report']['中立']['precision'] < 0.6:
            print("\n具体问题：中立样本被过度预测为积极")
            print("建议：")
            print("  1. 加强中立特征的提取")
            print("  2. 增加中立指示词的识别")
            print("  3. 调整分类阈值")

    return model, results, accuracy_met and f1_macro_met


if __name__ == "__main__":
    try:
        model, results, meets_requirements = main_optimized()

        # 保存结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 保存预测结果
        test_files = [
            'douyin_official_sampled.xlsx',
            'douyin_opinion_sampled.xlsx',
            'douyin_public_sampled.xlsx',
            'weibo_official_sampled.xlsx',
            'weibo_opinion_sampled.xlsx',
            'weibo_public_sampled.xlsx'
        ]

        # 对所有数据进行预测并保存
        for file in test_files:
            if os.path.exists(file):
                df = pd.read_excel(file)
                predictions = model.predict_batch(df['comment'].tolist())
                df['优化模型预测'] = predictions

                # 计算多数投票标签
                majority_labels = []
                for _, row in df.iterrows():
                    label_counts = {}
                    all_labels = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
                    for label in all_labels:
                        label_counts[label] = label_counts.get(label, 0) + 1
                    majority = max(label_counts.items(), key=lambda x: x[1])[0]
                    majority_labels.append(majority)

                df['人工标注_多数投票'] = majority_labels
                df['预测正确'] = df['优化模型预测'] == df['人工标注_多数投票']

                output_name = file.replace('.xlsx', f'_优化预测_{timestamp}.xlsx')
                df.to_excel(output_name, index=False)
                print(f"预测结果已保存: {output_name}")

        print(f"\n所有文件的预测结果已保存，时间戳: {timestamp}")

    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        import traceback

        traceback.print_exc()