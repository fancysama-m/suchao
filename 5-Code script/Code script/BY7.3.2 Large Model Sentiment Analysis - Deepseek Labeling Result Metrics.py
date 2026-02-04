import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from itertools import product
import warnings
import os

warnings.filterwarnings('ignore')


# ==================== 添加中文字体支持 ====================
def setup_chinese_font(font_path=None):
    """
    设置中文字体，解决图表中文显示问题
    """
    # 方法1: 使用指定的字体文件
    if font_path and os.path.exists(font_path):
        try:
            matplotlib.font_manager.fontManager.addfont(font_path)
            font_name = matplotlib.font_manager.FontProperties(fname=font_path).get_name()
            matplotlib.rcParams['font.sans-serif'] = [font_name]
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"✓ 已设置中文字体: {font_name}")
            return True
        except Exception as e:
            print(f"警告: 设置指定字体失败: {e}")

    # 方法2: 尝试使用系统自带的中文字体
    system_fonts = [
        'SimHei',  # 黑体
        'Microsoft YaHei',  # 微软雅黑
        'Arial Unicode MS',
        'DejaVu Sans',
        'WenQuanYi Zen Hei',
        'Noto Sans CJK SC',
        'FangSong',  # 仿宋
        'KaiTi',  # 楷体
    ]

    available_fonts = []
    for font in system_fonts:
        try:
            matplotlib.font_manager.fontManager.findfont(font)
            available_fonts.append(font)
        except:
            pass

    if available_fonts:
        matplotlib.rcParams['font.sans-serif'] = [available_fonts[0]]
        matplotlib.rcParams['axes.unicode_minus'] = False
        print(f"✓ 已使用系统字体: {available_fonts[0]}")
        return True

    print("警告: 未找到合适的中文字体，图表中文可能显示异常")
    return False


# 在程序开始处设置中文字体
# 优先使用SIMLI.TTF，如果不存在则使用系统字体
current_dir = os.path.dirname(os.path.abspath(__file__))
simli_font = os.path.join(current_dir, "SIMLI.TTF")

if os.path.exists(simli_font):
    font_setup_success = setup_chinese_font(simli_font)
else:
    print(f"警告: 未找到字体文件 SIMLI.TTF，将尝试使用系统字体")
    font_setup_success = setup_chinese_font()


# ==================== 主要评估函数 ====================
def evaluate_deepseek_performance(test_file_path, output_dir='results'):
    """
    评估DeepSeek模型的情感标注性能

    参数:
    test_file_path: 测试集文件路径
    output_dir: 结果输出目录
    """

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 1. 读取测试集数据
    print("=" * 60)
    print("开始评估DeepSeek模型性能")
    print("=" * 60)

    df = pd.read_excel(test_file_path)

    # 检查必要的列
    required_cols = ['final_label', 'deepseek_label']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"测试集缺少必要列: {col}")

    # 显示基本信息
    print(f"测试集大小: {len(df)} 条")
    print(f"文件路径: {test_file_path}")
    print(f"输出目录: {output_dir}")
    print(f"字体设置: {'成功' if font_setup_success else '失败'}")

    # 2. 数据预处理
    # 确保标签为字符串，并去除空格
    df['final_label_clean'] = df['final_label'].astype(str).str.strip()
    df['deepseek_label_clean'] = df['deepseek_label'].astype(str).str.strip()

    # 统一标签格式（处理可能的同义词）
    label_mapping = {
        '积极': '积极',
        '正面': '积极',
        'positive': '积极',
        'Positive': '积极',

        '中立': '中立',
        '中性': '中立',
        'neutral': '中立',
        'Neutral': '中立',

        '消极': '消极',
        '负面': '消极',
        'negative': '消极',
        'Negative': '消极'
    }

    df['final_label_clean'] = df['final_label_clean'].map(
        lambda x: label_mapping.get(x, x) if label_mapping.get(x, x) in ['积极', '中立', '消极'] else x
    )
    df['deepseek_label_clean'] = df['deepseek_label_clean'].map(
        lambda x: label_mapping.get(x, x) if label_mapping.get(x, x) in ['积极', '中立', '消极'] else x
    )

    # 检查标签类别
    unique_true = sorted(df['final_label_clean'].unique())
    unique_pred = sorted(df['deepseek_label_clean'].unique())
    print(f"\n人工标注类别: {unique_true}")
    print(f"DeepSeek预测类别: {unique_pred}")

    # 3. 计算基础准确率
    total = len(df)
    correct = (df['final_label_clean'] == df['deepseek_label_clean']).sum()
    accuracy = correct / total

    print(f"\n基础统计:")
    print(f"- 总样本数: {total}")
    print(f"- 正确预测数: {correct}")
    print(f"- 错误预测数: {total - correct}")
    print(f"- 准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # 4. 计算各类别详细指标
    labels = sorted(set(unique_true + unique_pred))

    print(f"\n使用类别: {labels}")

    # 确保所有标签都在labels中
    y_true = df['final_label_clean']
    y_pred = df['deepseek_label_clean']

    # 计算多分类指标
    precision_per_class = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    # 计算宏平均和加权平均
    precision_macro = precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)

    precision_weighted = precision_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)

    # 5. 创建详细的性能指标表
    performance_df = pd.DataFrame({
        '类别': labels,
        '精确率 (Precision)': precision_per_class,
        '召回率 (Recall)': recall_per_class,
        'F1分数': f1_per_class
    })

    # 添加样本数信息
    sample_counts = []
    for label in labels:
        true_count = (y_true == label).sum()
        pred_count = (y_pred == label).sum()
        correct_count = ((y_true == label) & (y_pred == label)).sum()
        sample_counts.append(f"{true_count}/{pred_count} ({correct_count}正确)")

    performance_df['样本数 (真实/预测)'] = sample_counts

    print(f"\n{'=' * 60}")
    print(f"{'DeepSeek模型性能详细指标':^60}")
    print(f"{'=' * 60}")
    print(performance_df.to_string(index=False))

    # 6. 计算汇总指标
    summary_metrics = pd.DataFrame({
        '指标类型': ['宏平均 (Macro)', '加权平均 (Weighted)', '准确率 (Accuracy)'],
        '精确率': [precision_macro, precision_weighted, np.nan],
        '召回率': [recall_macro, recall_weighted, np.nan],
        'F1分数': [f1_macro, f1_weighted, np.nan],
        '数值': [f1_macro, f1_weighted, accuracy]
    })

    print(f"\n{'=' * 60}")
    print(f"{'汇总性能指标':^60}")
    print(f"{'=' * 60}")
    print(summary_metrics.to_string(index=False))

    # 7. 混淆矩阵
    conf_matrix = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"\n{'=' * 60}")
    print(f"{'混淆矩阵':^60}")
    print(f"{'=' * 60}")
    print("行: 真实标签，列: 预测标签")

    # 创建混淆矩阵DataFrame
    conf_df = pd.DataFrame(conf_matrix,
                           index=[f"真实-{label}" for label in labels],
                           columns=[f"预测-{label}" for label in labels])
    print(conf_df)

    # 8. 计算每个类别的错误率
    error_rates = []
    for i, true_label in enumerate(labels):
        total_true = conf_matrix[i].sum()
        correct = conf_matrix[i][i]
        error = total_true - correct
        error_rate = error / total_true if total_true > 0 else 0
        error_rates.append({
            '类别': true_label,
            '总样本数': total_true,
            '正确数': correct,
            '错误数': error,
            '错误率': f"{error_rate:.2%}"
        })

    error_df = pd.DataFrame(error_rates)
    print(f"\n{'=' * 60}")
    print(f"{'各类别错误分析':^60}")
    print(f"{'=' * 60}")
    print(error_df.to_string(index=False))

    # 9. 可视化（现在包含中文字体支持）
    create_visualizations(conf_matrix, labels, performance_df, accuracy, output_dir)

    # 10. 保存详细结果
    save_detailed_results(df, performance_df, summary_metrics, conf_df, error_df, output_dir)

    # 11. 与人工标注一致性对比
    compare_with_human_agreement(df, output_dir)

    # 12. 生成研究结论
    generate_research_conclusion(accuracy, f1_macro, performance_df, output_dir)

    return {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'performance_df': performance_df,
        'confusion_matrix': conf_matrix
    }


def create_visualizations(conf_matrix, labels, performance_df, accuracy, output_dir):
    """创建可视化图表"""

    # 方法1: 显式设置中文字体（针对图表）
    try:
        # 尝试使用你的SIMLI字体
        font_path = "SIMLI.TTF"
        if os.path.exists(font_path):
            import matplotlib
            matplotlib.font_manager.fontManager.addfont(font_path)
            font_name = matplotlib.font_manager.FontProperties(fname=font_path).get_name()
            plt.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"✓ 已设置图表字体: {font_name}")
    except Exception as e:
        print(f"字体设置失败: {e}")
        # 回退到默认字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    # 创建图表（保持原有代码不变）
    plt.figure(figsize=(15, 10))

    # 1. 混淆矩阵热力图
    plt.subplot(2, 2, 1)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)

    # 显式设置标题字体（关键修复）
    plt.title(f'混淆矩阵 (准确率: {accuracy:.2%})', fontname='SimHei')
    plt.ylabel('真实标签', fontname='SimHei')
    plt.xlabel('预测标签', fontname='SimHei')

    # 2. 各类别性能对比
    plt.subplot(2, 2, 2)
    x = np.arange(len(labels))
    width = 0.25

    plt.bar(x - width, performance_df['精确率 (Precision)'], width, label='精确率', color='lightblue')
    plt.bar(x, performance_df['召回率 (Recall)'], width, label='召回率', color='lightgreen')
    plt.bar(x + width, performance_df['F1分数'], width, label='F1分数', color='lightcoral')

    plt.xlabel('情感类别', fontname='SimHei')
    plt.ylabel('分数', fontname='SimHei')
    plt.title('各类别性能指标对比', fontname='SimHei')
    plt.xticks(x, labels)
    plt.legend()
    plt.ylim(0, 1.1)

    # 添加数值标签（保持原有代码）
    for i in range(len(labels)):
        plt.text(i - width, performance_df['精确率 (Precision)'].iloc[i] + 0.02,
                 f"{performance_df['精确率 (Precision)'].iloc[i]:.2f}", ha='center')
        plt.text(i, performance_df['召回率 (Recall)'].iloc[i] + 0.02,
                 f"{performance_df['召回率 (Recall)'].iloc[i]:.2f}", ha='center')
        plt.text(i + width, performance_df['F1分数'].iloc[i] + 0.02,
                 f"{performance_df['F1分数'].iloc[i]:.2f}", ha='center')

    # 3. 准确率饼图
    plt.subplot(2, 2, 3)
    correct = np.trace(conf_matrix)
    total = np.sum(conf_matrix)
    incorrect = total - correct

    sizes = [correct, incorrect]
    labels_pie = [f'正确 ({correct})', f'错误 ({incorrect})']
    colors = ['lightgreen', 'lightcoral']

    plt.pie(sizes, labels=labels_pie, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.title(f'总体预测准确率: {accuracy:.2%}', fontname='SimHei')

    # 4. F1分数雷达图
    plt.subplot(2, 2, 4, polar=True)

    # 准备雷达图数据
    categories = labels
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    f1_scores = list(performance_df['F1分数'])
    f1_scores += f1_scores[:1]

    ax = plt.subplot(2, 2, 4, polar=True)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    plt.plot(angles, f1_scores, 'o-', linewidth=2)
    plt.fill(angles, f1_scores, alpha=0.25)

    # 显式设置雷达图标题字体
    plt.title('各类别F1分数雷达图', fontname='SimHei')
    plt.ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/performance_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\n可视化图表已保存到: {output_dir}/performance_visualization.png")



def save_detailed_results(df, performance_df, summary_metrics, conf_df, error_df, output_dir):
    """保存详细结果到文件"""

    # 1. 保存完整数据（包含预测结果）
    detailed_df = df.copy()
    detailed_df['预测正确'] = detailed_df['final_label_clean'] == detailed_df['deepseek_label_clean']

    # 保存到Excel
    with pd.ExcelWriter(f'{output_dir}/detailed_results.xlsx') as writer:
        # 原始数据
        detailed_df.to_excel(writer, sheet_name='原始数据', index=False)

        # 性能指标
        performance_df.to_excel(writer, sheet_name='各类别性能指标', index=False)

        # 汇总指标
        summary_metrics.to_excel(writer, sheet_name='汇总性能指标', index=False)

        # 混淆矩阵
        conf_df.to_excel(writer, sheet_name='混淆矩阵')

        # 错误分析
        error_df.to_excel(writer, sheet_name='错误分析', index=False)

        # 错误样本分析
        error_samples = detailed_df[~detailed_df['预测正确']].copy()
        error_samples['错误类型'] = error_samples.apply(
            lambda row: f"{row['final_label_clean']}→{row['deepseek_label_clean']}", axis=1
        )
        error_samples.to_excel(writer, sheet_name='错误样本详情', index=False)

    print(f"详细结果已保存到: {output_dir}/detailed_results.xlsx")

    # 2. 保存文本格式报告
    with open(f'{output_dir}/performance_report.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("DeepSeek模型情感分析性能评估报告\n")
        f.write("=" * 60 + "\n\n")

        f.write("1. 基础信息\n")
        f.write(f"   测试集大小: {len(df)} 条\n")
        f.write(f"   评估时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"   字体设置: {'成功' if font_setup_success else '失败'}\n\n")

        f.write("2. 总体性能\n")
        accuracy = (detailed_df['预测正确'].sum() / len(detailed_df))
        f.write(f"   准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)\n")

        f.write("\n3. 各类别详细指标\n")
        f.write(performance_df.to_string(index=False) + "\n\n")

        f.write("4. 汇总指标\n")
        f.write(summary_metrics.to_string(index=False) + "\n\n")

        f.write("5. 混淆矩阵\n")
        f.write(conf_df.to_string() + "\n\n")

        f.write("6. 错误分析\n")
        f.write(error_df.to_string(index=False) + "\n\n")

        f.write("7. 主要发现\n")
        # 找出表现最好和最差的类别
        best_class = performance_df.loc[performance_df['F1分数'].idxmax()]
        worst_class = performance_df.loc[performance_df['F1分数'].idxmin()]

        f.write(f"   - 表现最好的类别: {best_class['类别']} (F1: {best_class['F1分数']:.3f})\n")
        f.write(f"   - 表现最差的类别: {worst_class['类别']} (F1: {worst_class['F1分数']:.3f})\n")

        # 最常见的错误类型
        error_types = detailed_df[~detailed_df['预测正确']].groupby(
            ['final_label_clean', 'deepseek_label_clean']
        ).size().sort_values(ascending=False)

        if len(error_types) > 0:
            f.write(
                f"   - 最常见的错误类型: {error_types.index[0][0]}→{error_types.index[0][1]} ({error_types.iloc[0]}次)\n")

    print(f"文本报告已保存到: {output_dir}/performance_report.txt")


def compare_with_human_agreement(df, output_dir):
    """与人工标注一致性进行对比"""

    # 计算人工标注一致性（基于原始的三个标注）
    if all(col in df.columns for col in ['情感类别1', '情感类别2', '情感类别3']):
        print(f"\n{'=' * 60}")
        print(f"{'与人工标注一致性对比':^60}")
        print(f"{'=' * 60}")

        # 计算人工标注的一致性水平
        def calculate_human_agreement(row):
            votes = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
            unique_votes = len(set(votes))
            if unique_votes == 1:
                return '完全一致'  # 三人完全一致
            elif unique_votes == 2:
                return '多数一致'  # 两人一致
            else:
                return '完全分歧'  # 三人各不同

        df['human_agreement'] = df.apply(calculate_human_agreement, axis=1)

        # 计算DeepSeek在不同一致性水平下的表现
        agreement_levels = ['完全一致', '多数一致', '完全分歧']

        results = []
        for level in agreement_levels:
            subset = df[df['human_agreement'] == level]
            if len(subset) > 0:
                accuracy = (subset['final_label_clean'] == subset['deepseek_label_clean']).sum() / len(subset)
                results.append({
                    '一致性水平': level,
                    '样本数': len(subset),
                    'DeepSeek准确率': f"{accuracy:.2%}",
                    '占比': f"{len(subset) / len(df):.2%}"
                })

        agreement_df = pd.DataFrame(results)
        print(agreement_df.to_string(index=False))

        # 保存对比结果
        agreement_df.to_excel(f'{output_dir}/human_agreement_comparison.xlsx', index=False)
        print(f"\n人工标注一致性对比已保存到: {output_dir}/human_agreement_comparison.xlsx")


def generate_research_conclusion(accuracy, f1_macro, performance_df, output_dir):
    """生成研究结论"""

    print(f"\n{'=' * 60}")
    print(f"{'研究结论与建议':^60}")
    print(f"{'=' * 60}")

    # 检查是否达到研究要求
    research_requirements = {
        '准确率': (accuracy, 0.75, '≥75%'),
        '宏平均F1': (f1_macro, 0.70, '≥70%')
    }

    conclusions = []

    for metric, (value, threshold, requirement) in research_requirements.items():
        if value >= threshold:
            conclusions.append(f"✓ {metric}: {value:.2%} {requirement} (已达到)")
        else:
            conclusions.append(f"✗ {metric}: {value:.2%} {requirement} (未达到)")

    print("\n研究要求达成情况:")
    for conclusion in conclusions:
        print(f"  {conclusion}")

    # 找出表现最好和最差的类别
    best_class = performance_df.loc[performance_df['F1分数'].idxmax()]
    worst_class = performance_df.loc[performance_df['F1分数'].idxmin()]

    print(f"\n模型表现分析:")
    print(f"  1. 模型在'{best_class['类别']}'类别上表现最佳 (F1: {best_class['F1分数']:.3f})")
    print(f"  2. 模型在'{worst_class['类别']}'类别上表现最差 (F1: {worst_class['F1分数']:.3f})")

    # 给出改进建议
    print(f"\n改进建议:")

    if accuracy < 0.75:
        print("  1. 准确率未达到研究要求，建议:")
        print("     - 增加few-shot示例的数量和质量")
        print("     - 优化提示工程，提供更清晰的分类标准")
        print("     - 考虑数据平衡问题，某些类别可能样本不足")
    else:
        print("  1. 准确率达到研究要求，模型表现良好")

    if worst_class['F1分数'] < 0.60:
        print(f"  2. '{worst_class['类别']}'类别表现较差，建议:")
        print("     - 为该类别提供更多代表性示例")
        print("     - 检查该类别的标注标准是否清晰")
        print("     - 分析错误样本，找出模型混淆的原因")

    # 判断模型是否可用于研究
    if accuracy >= 0.75 and f1_macro >= 0.70:
        print(f"\n✅ 结论: DeepSeek模型满足研究要求，可以用于社交媒体情感分析研究")
        print("      建议继续使用该模型进行全量数据标注")
    else:
        print(f"\n❌ 结论: DeepSeek模型未完全满足研究要求，需要进一步优化")
        print("      不建议直接用于全量数据标注")

    # 保存结论
    with open(f'{output_dir}/research_conclusion.txt', 'w', encoding='utf-8') as f:
        f.write("DeepSeek模型情感分析研究结论\n")
        f.write("=" * 50 + "\n\n")

        f.write("一、研究要求达成情况\n")
        for conclusion in conclusions:
            f.write(f"{conclusion}\n")

        f.write("\n二、模型表现分析\n")
        f.write(f"最佳表现类别: {best_class['类别']} (F1: {best_class['F1分数']:.3f})\n")
        f.write(f"最差表现类别: {worst_class['类别']} (F1: {worst_class['F1分数']:.3f})\n")

        f.write("\n三、结论与建议\n")
        if accuracy >= 0.75 and f1_macro >= 0.70:
            f.write("DeepSeek模型满足研究要求，可以用于社交媒体情感分析研究。\n")
            f.write("建议继续使用该模型进行全量数据标注。\n")
        else:
            f.write("DeepSeek模型未完全满足研究要求，需要进一步优化。\n")
            f.write("不建议直接用于全量数据标注。\n")


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 设置测试集文件路径
    test_file_path = "test_set_400_samples.xlsx"

    # 检查文件是否存在
    if not os.path.exists(test_file_path):
        print(f"错误: 找不到文件 {test_file_path}")
        print("请确保文件在当前目录下，或提供正确的文件路径")
        exit(1)

    try:
        # 评估DeepSeek模型性能
        print("正在初始化评估环境...")
        print(f"当前目录: {os.getcwd()}")
        print(f"字体文件 SIMLI.TTF 存在: {os.path.exists(simli_font)}")

        results = evaluate_deepseek_performance(
            test_file_path=test_file_path,
            output_dir='deepseek_evaluation_results'
        )

        print(f"\n{'=' * 60}")
        print(f"{'评估完成！':^60}")
        print(f"{'=' * 60}")

        # 显示关键结果
        print(f"\n关键结果摘要:")
        print(f"- 准确率: {results['accuracy']:.2%}")
        print(f"- 宏平均F1分数: {results['f1_macro']:.2%}")
        print(f"- 宏平均精确率: {results['precision_macro']:.2%}")
        print(f"- 宏平均召回率: {results['recall_macro']:.2%}")

        # 检查研究要求
        if results['accuracy'] >= 0.75 and results['f1_macro'] >= 0.70:
            print(f"\n🎉 恭喜！DeepSeek模型达到研究要求！")
            print(f"   准确率: {results['accuracy']:.2%} ≥ 75%")
            print(f"   宏平均F1: {results['f1_macro']:.2%} ≥ 70%")
        else:
            print(f"\n⚠️  注意：DeepSeek模型未完全达到研究要求")
            if results['accuracy'] < 0.75:
                print(f"   准确率: {results['accuracy']:.2%} < 75%")
            if results['f1_macro'] < 0.70:
                print(f"   宏平均F1: {results['f1_macro']:.2%} < 70%")

        print(f"\n所有结果文件已保存到: deepseek_evaluation_results/ 目录")

    except Exception as e:
        print(f"评估过程中发生错误: {str(e)}")
        import traceback

        traceback.print_exc()