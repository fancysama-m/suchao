import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import glob


def create_train_test_sets(file_list, test_size=0.2, random_state=42):
    """
    从多个标注文件中创建训练集和测试集

    参数:
    file_list: 文件路径列表
    test_size: 测试集比例 (默认0.2)
    random_state: 随机种子，确保可重复性
    """

    all_data = []

    for file_path in file_list:
        print(f"处理文件: {file_path}")
        try:
            df = pd.read_excel(file_path)

            # 检查必要列
            required_cols = ['comment', '情感类别1', '情感类别2', '情感类别3']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"  警告: 缺少列 {missing_cols}，跳过")
                continue

            # 多数投票确定最终标签
            def majority_vote(row):
                votes = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
                # 统计票数
                vote_counts = {}
                for vote in votes:
                    vote_counts[vote] = vote_counts.get(vote, 0) + 1

                # 找出最高票数
                max_votes = max(vote_counts.values())
                # 找出所有获得最高票数的类别
                winning_classes = [cls for cls, count in vote_counts.items() if count == max_votes]

                # 如果平票，选择第一个标注者的结果（或可以用其他策略）
                return winning_classes[0]

            # 应用多数投票
            df['final_label'] = df.apply(majority_vote, axis=1)

            # 计算一致性程度（用于分析）
            def calculate_agreement(row):
                votes = [row['情感类别1'], row['情感类别2'], row['情感类别3']]
                unique_votes = len(set(votes))
                if unique_votes == 1:
                    return '完全一致'  # 三人完全一致
                elif unique_votes == 2:
                    return '多数一致'  # 两人一致
                else:
                    return '完全分歧'  # 三人各不同

            df['agreement_level'] = df.apply(calculate_agreement, axis=1)

            # 添加平台和主体类型信息
            if 'douyin' in file_path:
                df['platform'] = '抖音'
            elif 'weibo' in file_path:
                df['platform'] = '微博'
            else:
                df['platform'] = '未知'

            if 'official' in file_path:
                df['source_type'] = '官方媒体'
            elif 'opinion' in file_path:
                df['source_type'] = '意见领袖'
            elif 'public' in file_path:
                df['source_type'] = '普通网民'
            else:
                df['source_type'] = '未知'

            # 只保留需要的列
            df = df[['comment', 'final_label', 'agreement_level', 'platform', 'source_type',
                     '情感类别1', '情感类别2', '情感类别3']]

            all_data.append(df)
            print(f"  已处理 {len(df)} 条数据")

        except Exception as e:
            print(f"  处理文件时出错: {str(e)}")
            continue

    if not all_data:
        print("错误: 没有成功处理任何文件!")
        return None, None

    # 合并所有数据
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n总共处理了 {len(combined_df)} 条数据")

    # 显示数据分布
    print("\n数据分布:")
    print("1. 平台分布:")
    print(combined_df['platform'].value_counts())
    print("\n2. 主体类型分布:")
    print(combined_df['source_type'].value_counts())
    print("\n3. 情感标签分布:")
    print(combined_df['final_label'].value_counts())
    print("\n4. 标注一致性分布:")
    print(combined_df['agreement_level'].value_counts())

    # 按照最终标签进行分层抽样，确保训练集和测试集的标签分布一致
    X = combined_df['comment']
    y = combined_df['final_label']

    # 使用stratify参数确保分层抽样
    X_train, X_test, y_train, y_test = train_test_split(
        combined_df, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # 分层抽样
    )

    # 创建训练集和测试集DataFrame
    train_df = X_train.copy()
    test_df = X_test.copy()

    print(f"\n数据集分割完成:")
    print(f"- 训练集: {len(train_df)} 条 ({100 * (1 - test_size):.1f}%)")
    print(f"- 测试集: {len(test_df)} 条 ({100 * test_size:.1f}%)")

    # 检查分割后的分布
    print("\n训练集标签分布:")
    print(train_df['final_label'].value_counts())
    print("\n测试集标签分布:")
    print(test_df['final_label'].value_counts())

    # 计算标签分布比例（确保分层成功）
    train_dist = train_df['final_label'].value_counts(normalize=True).sort_index()
    test_dist = test_df['final_label'].value_counts(normalize=True).sort_index()
    combined_dist = combined_df['final_label'].value_counts(normalize=True).sort_index()

    distribution_check = pd.DataFrame({
        '全集比例': combined_dist,
        '训练集比例': train_dist,
        '测试集比例': test_dist
    })

    print("\n标签分布对比（分层抽样检查）:")
    print(distribution_check)

    # 保存训练集和测试集
    train_file = f'train_set_{len(train_df)}_samples.xlsx'
    test_file = f'test_set_{len(test_df)}_samples.xlsx'

    train_df.to_excel(train_file, index=False)
    test_df.to_excel(test_file, index=False)

    print(f"\n文件已保存:")
    print(f"- 训练集: {train_file}")
    print(f"- 测试集: {test_file}")

    # 创建few-shot示例文件（从训练集中抽取少量样本）
    create_few_shot_examples(train_df, num_examples_per_class=5)

    return train_df, test_df


def create_few_shot_examples(train_df, num_examples_per_class=5):
    """
    创建few-shot学习示例
    """
    # 按类别分组
    examples_by_class = {}
    categories = train_df['final_label'].unique()

    for category in categories:
        category_samples = train_df[train_df['final_label'] == category]

        # 选择标注一致性高的样本
        high_agreement = category_samples[category_samples['agreement_level'] == '完全一致']

        if len(high_agreement) >= num_examples_per_class:
            selected = high_agreement.sample(n=num_examples_per_class, random_state=42)
        else:
            # 如果完全一致的样本不够，使用多数一致的样本
            majority_agreement = category_samples[category_samples['agreement_level'] == '多数一致']
            if len(high_agreement) + len(majority_agreement) >= num_examples_per_class:
                selected = pd.concat([
                    high_agreement,
                    majority_agreement.sample(n=num_examples_per_class - len(high_agreement), random_state=42)
                ])
            else:
                # 如果还不够，随机选择
                selected = category_samples.sample(n=num_examples_per_class, random_state=42)

        examples_by_class[category] = selected

    # 合并所有示例
    few_shot_examples = pd.concat(examples_by_class.values(), ignore_index=True)

    # 创建few-shot提示模板
    prompt_template = create_prompt_template(few_shot_examples)

    # 保存few-shot示例
    few_shot_file = f'few_shot_examples_{len(few_shot_examples)}_samples.xlsx'
    few_shot_examples.to_excel(few_shot_file, index=False)

    # 保存提示模板
    with open('few_shot_prompt_template.txt', 'w', encoding='utf-8') as f:
        f.write(prompt_template)

    print(f"\nFew-shot学习文件已创建:")
    print(f"- 示例文件: {few_shot_file}")
    print(f"- 提示模板: few_shot_prompt_template.txt")

    return few_shot_examples


def create_prompt_template(examples_df):
    """
    创建few-shot提示模板
    """
    template = """# 苏超话题情感分析任务

## 任务说明
请分析以下关于"苏超"（江苏省城市足球联赛）的评论，判断其情感倾向。

## 情感分类标准
1. 积极正面：表达赞扬、支持、喜爱、期待等积极情感
2. 中立理性：客观陈述事实，无明显情感倾向
3. 消极负面：表达批评、质疑、反对、失望等消极情感

## 示例（Few-shot Learning）

"""

    # 添加示例
    for idx, row in examples_df.iterrows():
        template += f"示例 {idx + 1}:\n"
        template += f"评论: {row['comment']}\n"
        template += f"情感: {row['final_label']}\n\n"

    template += """## 待分类评论

请分析以下评论的情感倾向，只输出情感类别（积极/中立/消极）：

评论: {input_text}
情感: """

    return template


# 主程序
if __name__ == "__main__":
    # 文件列表
    file_list = [
        'douyin_official_sampled.xlsx',
        'douyin_opinion_sampled.xlsx',
        'douyin_public_sampled.xlsx',
        'weibo_official_sampled.xlsx',
        'weibo_opinion_sampled.xlsx',
        'weibo_public_sampled.xlsx'
    ]

    # 检查文件是否存在
    available_files = []
    for file in file_list:
        if os.path.exists(file):
            available_files.append(file)
        else:
            print(f"警告: 文件 {file} 不存在")

    if available_files:
        print(f"找到 {len(available_files)} 个文件，开始创建训练集和测试集...")
        train_df, test_df = create_train_test_sets(
            available_files,
            test_size=0.2,  # 80%训练，20%测试
            random_state=42  # 确保可重复性
        )

        if train_df is not None and test_df is not None:
            print("\n" + "=" * 60)
            print("训练集和测试集创建完成！")
            print("=" * 60)

            # 提供下一步建议
            print("\n下一步建议:")
            print("1. 使用训练集（train_set_*.xlsx）进行few-shot prompt learning")
            print("2. 使用few_shot_prompt_template.txt作为提示模板")
            print("3. 用测试集（test_set_*.xlsx）评估模型性能")
            print("4. 计算准确率、精确率、召回率、F1分数等指标")

            # 提供评估代码框架
            print("\n评估代码框架:")
            print("""
# 评估DeepSeek模型性能
def evaluate_deepseek_model(test_df, prompt_template):
    correct = 0
    total = len(test_df)

    for idx, row in test_df.iterrows():
        # 1. 构建完整提示
        full_prompt = prompt_template.format(input_text=row['comment'])

        # 2. 调用DeepSeek API
        # response = call_deepseek_api(full_prompt)
        # predicted_label = extract_label_from_response(response)

        # 3. 与真实标签比较
        # if predicted_label == row['final_label']:
        #     correct += 1

    accuracy = correct / total
    print(f"准确率: {accuracy:.4f}")

    # 计算更多指标...
""")
    else:
        print("错误: 没有找到任何标注文件!")