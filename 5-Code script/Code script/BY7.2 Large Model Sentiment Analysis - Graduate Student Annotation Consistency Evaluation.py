import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score
import itertools
import os


def calculate_kappa_for_all_files(file_list):
    """
    计算所有文件的标注一致性
    """
    all_results = []

    for file_path in file_list:
        try:
            # 读取Excel文件
            df = pd.read_excel(file_path)

            # 检查是否有足够的标注列
            required_cols = ['情感类别1', '情感类别2', '情感类别3']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"警告: 文件 {file_path} 缺少列: {missing_cols}，跳过")
                continue

            # 提取标注列并转换为字符串
            col1 = df['情感类别1'].astype(str).str.strip()
            col2 = df['情感类别2'].astype(str).str.strip()
            col3 = df['情感类别3'].astype(str).str.strip()

            # 检查数据是否为空
            if len(col1) == 0:
                print(f"警告: 文件 {file_path} 没有数据，跳过")
                continue

            # 计算两两之间的Kappa系数
            kappa_12 = cohen_kappa_score(col1, col2)
            kappa_13 = cohen_kappa_score(col1, col3)
            kappa_23 = cohen_kappa_score(col2, col3)

            # 计算平均Kappa
            avg_kappa = np.mean([kappa_12, kappa_13, kappa_23])

            # 计算Fleiss' Kappa (适用于多个评分者)
            n_samples = len(df)
            all_ratings = pd.concat([col1, col2, col3])
            categories = sorted(set(all_ratings))
            category_map = {cat: i for i, cat in enumerate(categories)}

            # 创建评分矩阵
            rating_matrix = np.zeros((n_samples, len(categories)))
            for i in range(n_samples):
                ratings = [col1.iloc[i], col2.iloc[i], col3.iloc[i]]
                for rating in ratings:
                    if rating in category_map:
                        rating_matrix[i, category_map[rating]] += 1

            # 计算Fleiss' Kappa
            n_raters = 3
            P = np.sum(rating_matrix, axis=0) / (n_samples * n_raters)

            P_i = np.sum(rating_matrix * (rating_matrix - 1), axis=1) / (n_raters * (n_raters - 1))
            P_bar = np.mean(P_i)

            P_e = np.sum(P ** 2)

            if 1 - P_e == 0:
                fleiss_kappa = 1 if P_bar == 1 else 0
            else:
                fleiss_kappa = (P_bar - P_e) / (1 - P_e)

            # 评估一致性
            if fleiss_kappa >= 0.70:
                consistency_assessment = '强一致性 (≥0.70)'
            elif fleiss_kappa >= 0.40:
                consistency_assessment = '中等一致性 (0.40-0.70)'
            else:
                consistency_assessment = '弱一致性 (<0.40)'

            # 收集结果
            result = {
                '文件': file_path,
                '样本数': n_samples,
                'Kappa_12': round(kappa_12, 4),
                'Kappa_13': round(kappa_13, 4),
                'Kappa_23': round(kappa_23, 4),
                '平均Kappa': round(avg_kappa, 4),
                'Fleiss_Kappa': round(fleiss_kappa, 4),
                '一致性评估': consistency_assessment
            }

            all_results.append(result)

            # 打印详细结果
            print(f"\n{'=' * 60}")
            print(f"文件: {file_path}")
            print(f"样本数: {n_samples}")
            print(f"标注者1 vs 标注者2 Kappa: {kappa_12:.4f}")
            print(f"标注者1 vs 标注者3 Kappa: {kappa_13:.4f}")
            print(f"标注者2 vs 标注者3 Kappa: {kappa_23:.4f}")
            print(f"平均Kappa系数: {avg_kappa:.4f}")
            print(f"Fleiss' Kappa系数: {fleiss_kappa:.4f}")
            print(f"一致性评估: {consistency_assessment}")

            # 显示类别分布
            print(f"\n类别分布:")
            for cat in categories:
                count1 = (col1 == cat).sum()
                count2 = (col2 == cat).sum()
                count3 = (col3 == cat).sum()
                print(f"  类别 '{cat}': 标注者1={count1}, 标注者2={count2}, 标注者3={count3}")

        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {str(e)}")
            continue

    if not all_results:
        print("错误: 没有成功处理任何文件!")
        return None

    # 创建汇总DataFrame
    summary_df = pd.DataFrame(all_results)

    # 计算整体一致性
    all_dfs = []
    for file_path in file_list:
        try:
            df = pd.read_excel(file_path)
            all_dfs.append(df)
        except:
            continue

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)

        # 检查是否有标注列
        if all(col in combined_df.columns for col in ['情感类别1', '情感类别2', '情感类别3']):
            # 提取标注列并转换为字符串
            col1_all = combined_df['情感类别1'].astype(str).str.strip()
            col2_all = combined_df['情感类别2'].astype(str).str.strip()
            col3_all = combined_df['情感类别3'].astype(str).str.strip()

            # 计算整体Kappa
            kappa_12_all = cohen_kappa_score(col1_all, col2_all)
            kappa_13_all = cohen_kappa_score(col1_all, col3_all)
            kappa_23_all = cohen_kappa_score(col2_all, col3_all)
            avg_kappa_all = np.mean([kappa_12_all, kappa_13_all, kappa_23_all])

            # 计算整体Fleiss' Kappa
            n_samples_all = len(combined_df)
            all_ratings_all = pd.concat([col1_all, col2_all, col3_all])
            categories_all = sorted(set(all_ratings_all))
            category_map_all = {cat: i for i, cat in enumerate(categories_all)}

            rating_matrix_all = np.zeros((n_samples_all, len(categories_all)))
            for i in range(n_samples_all):
                ratings = [col1_all.iloc[i], col2_all.iloc[i], col3_all.iloc[i]]
                for rating in ratings:
                    if rating in category_map_all:
                        rating_matrix_all[i, category_map_all[rating]] += 1

            n_raters_all = 3
            P_all = np.sum(rating_matrix_all, axis=0) / (n_samples_all * n_raters_all)

            P_i_all = np.sum(rating_matrix_all * (rating_matrix_all - 1), axis=1) / (n_raters_all * (n_raters_all - 1))
            P_bar_all = np.mean(P_i_all)

            P_e_all = np.sum(P_all ** 2)

            if 1 - P_e_all == 0:
                fleiss_kappa_all = 1 if P_bar_all == 1 else 0
            else:
                fleiss_kappa_all = (P_bar_all - P_e_all) / (1 - P_e_all)

            # 评估整体一致性
            if fleiss_kappa_all >= 0.70:
                overall_assessment = '强一致性 (≥0.70)'
            elif fleiss_kappa_all >= 0.40:
                overall_assessment = '中等一致性 (0.40-0.70)'
            else:
                overall_assessment = '弱一致性 (<0.40)'

            print(f"\n{'=' * 60}")
            print(f"{'整体汇总':^60}")
            print(f"{'=' * 60}")
            print(f"总样本数: {n_samples_all}")
            print(f"总体标注者1 vs 标注者2 Kappa: {kappa_12_all:.4f}")
            print(f"总体标注者1 vs 标注者3 Kappa: {kappa_13_all:.4f}")
            print(f"总体标注者2 vs 标注者3 Kappa: {kappa_23_all:.4f}")
            print(f"总体平均Kappa系数: {avg_kappa_all:.4f}")
            print(f"总体Fleiss' Kappa系数: {fleiss_kappa_all:.4f}")
            print(f"总体一致性评估: {overall_assessment}")

            # 创建总体结果行
            overall_result = pd.DataFrame([{
                '文件': 'ALL_FILES',
                '样本数': n_samples_all,
                'Kappa_12': round(kappa_12_all, 4),
                'Kappa_13': round(kappa_13_all, 4),
                'Kappa_23': round(kappa_23_all, 4),
                '平均Kappa': round(avg_kappa_all, 4),
                'Fleiss_Kappa': round(fleiss_kappa_all, 4),
                '一致性评估': overall_assessment
            }])

            # 使用concat合并而不是append
            summary_df = pd.concat([summary_df, overall_result], ignore_index=True)

    return summary_df


# 文件列表
file_list = [
    'douyin_official_sampled.xlsx',
    'douyin_opinion_sampled.xlsx',
    'douyin_public_sampled.xlsx',
    'weibo_official_sampled.xlsx',
    'weibo_opinion_sampled.xlsx',
    'weibo_public_sampled.xlsx'
]

# 检查哪些文件存在
available_files = []
for file in file_list:
    if os.path.exists(file):
        available_files.append(file)
        print(f"找到文件: {file}")
    else:
        print(f"未找到文件: {file}")

if available_files:
    print(f"\n找到 {len(available_files)} 个文件，开始计算一致性...")
    results = calculate_kappa_for_all_files(available_files)

    if results is not None:
        # 保存结果到Excel
        results.to_excel('标注一致性评估结果.xlsx', index=False)
        print(f"\n详细结果已保存到: 标注一致性评估结果.xlsx")

        # 显示简要汇总
        print(f"\n{'=' * 60}")
        print(f"{'一致性评估汇总表':^60}")
        print(f"{'=' * 60}")

        # 格式化输出
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', 30)

        display_df = results.copy()
        display_df['文件'] = display_df['文件'].apply(lambda x: os.path.basename(x) if isinstance(x, str) else x)

        print(display_df[['文件', '样本数', '平均Kappa', 'Fleiss_Kappa', '一致性评估']].to_string(index=False))

        # 提供建议
        print(f"\n{'=' * 60}")
        print("一致性评估标准:")
        print("- Kappa ≥ 0.70: 强一致性（可用于研究）")
        print("- 0.40 ≤ Kappa < 0.70: 中等一致性（建议讨论分歧点）")
        print("- Kappa < 0.40: 弱一致性（需要重新制定标注标准）")

        # 检查是否满足研究要求
        if 'Fleiss_Kappa' in results.columns:
            overall_kappa = results[results['文件'] == 'ALL_FILES']['Fleiss_Kappa'].iloc[0] if 'ALL_FILES' in results[
                '文件'].values else results['Fleiss_Kappa'].mean()
            if overall_kappa >= 0.70:
                print(f"\n✓ 总体一致性达到研究要求 (Kappa = {overall_kappa:.4f} ≥ 0.70)")
            else:
                print(f"\n✗ 总体一致性未达到研究要求 (Kappa = {overall_kappa:.4f} < 0.70)")
                print("  建议: 重新讨论标注标准，统一标注规范")
else:
    print("\n错误: 未找到任何标注文件!")
    print("请确保以下文件存在于当前目录：")
    for file in file_list:
        print(f"  - {file}")

    # 提供一个简化的测试版本，只处理当前文件
    print("\n尝试使用当前目录下的Excel文件...")
    import glob

    excel_files = glob.glob("*.xlsx")
    if excel_files:
        print(f"找到Excel文件: {excel_files}")
        print("将使用这些文件进行分析...")
        results = calculate_kappa_for_all_files(excel_files)
        if results is not None:
            results.to_excel('标注一致性评估结果.xlsx', index=False)
            print(f"结果已保存到: 标注一致性评估结果.xlsx")