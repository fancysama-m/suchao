"""
苏超研究数据分层抽样脚本
根据时间分层，确保样本在时间维度上的代表性
作者：DeepSeek
日期：2024年1月
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class TimeStratifiedSampler:
    """
    考虑时间分层的抽样器
    确保样本在不同时间段的代表性
    """

    def __init__(self, random_seed=42):
        """
        初始化抽样器

        参数：
        random_seed: 随机种子，确保可重复性
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)

        # 抽样方案A（标准研究方案）
        self.sampling_plan = {
            'weibo_official': 300,  # 微博官方媒体
            'weibo_opinion': 300,  # 微博意见领袖
            'weibo_public': 400,  # 微博普通网民
            'douyin_official': 200,  # 抖音官方媒体
            'douyin_opinion': 300,  # 抖音意见领袖
            'douyin_public': 500  # 抖音普通网民
        }

        # 数据文件映射
        self.file_mapping = {
            'weibo_official': 'BY大模型情感分析-微博-官方媒体.xlsx',
            'weibo_opinion': 'BY大模型情感分析-微博-意见领袖.xlsx',
            'weibo_public': 'BY大模型情感分析-微博-普通网民.xlsx',
            'douyin_official': 'BY大模型情感分析-抖音-官方媒体.xlsx',
            'douyin_opinion': 'BY大模型情感分析-抖音-意见领袖.xlsx',
            'douyin_public': 'BY大模型情感分析-抖音-普通网民.xlsx'
        }

        # 时间列名尝试列表
        self.time_columns = ['发布时间', 'created_time', '发布时间', '发布时间', '发布时间']

    def detect_time_column(self, df):
        """
        检测数据框中的时间列

        参数：
        df: 数据框

        返回：
        时间列名，如果未找到则返回None
        """
        for col in self.time_columns:
            if col in df.columns:
                # 尝试转换为日期时间
                try:
                    test_value = df[col].iloc[0]
                    if pd.notna(test_value):
                        # 尝试转换第一个非空值
                        pd.to_datetime(test_value)
                        return col
                except:
                    continue

        # 如果标准列名未找到，尝试查找包含"时间"或"date"的列
        for col in df.columns:
            if '时间' in col or 'date' in col.lower() or 'time' in col.lower():
                try:
                    test_value = df[col].iloc[0]
                    if pd.notna(test_value):
                        pd.to_datetime(test_value)
                        return col
                except:
                    continue

        return None

    def parse_time_info(self, df, time_column):
        """
        解析时间信息，提取月份

        参数：
        df: 数据框
        time_column: 时间列名

        返回：
        添加了月份信息的数据框
        """
        df_copy = df.copy()

        try:
            # 转换为日期时间格式
            df_copy['datetime'] = pd.to_datetime(df_copy[time_column], errors='coerce')

            # 删除无法解析时间的行
            df_copy = df_copy.dropna(subset=['datetime'])

            # 提取月份
            df_copy['month'] = df_copy['datetime'].dt.month

            # 提取星期几（可选）
            df_copy['weekday'] = df_copy['datetime'].dt.weekday

            print(f"  时间范围: {df_copy['datetime'].min().date()} 到 {df_copy['datetime'].max().date()}")
            print(f"  覆盖月份: {sorted(df_copy['month'].unique())}")

            return df_copy

        except Exception as e:
            print(f"  时间解析错误: {e}")
            return df_copy

    def time_stratified_sampling(self, df, n_samples, time_column=None):
        """
        考虑时间分层的抽样

        参数：
        df: 待抽样数据框
        n_samples: 目标样本量
        time_column: 时间列名（可选）

        返回：
        抽样结果数据框
        """
        print(f"  目标样本量: {n_samples}")
        print(f"  原始数据量: {len(df)}")

        # 如果数据量小于等于目标样本量，直接返回全部数据
        if len(df) <= n_samples:
            print(f"  数据量不足，返回全部 {len(df)} 条")
            return df.copy()

        # 如果未指定时间列，尝试检测
        if time_column is None:
            time_column = self.detect_time_column(df)

        # 如果没有时间列，进行简单随机抽样
        if time_column is None:
            print(f"  未找到时间列，进行简单随机抽样")
            return df.sample(n=n_samples, random_state=self.random_seed)

        print(f"  使用时间列: {time_column}")

        # 解析时间信息
        df_with_time = self.parse_time_info(df, time_column)

        # 检查是否有足够的数据进行时间分层
        if 'month' not in df_with_time.columns or len(df_with_time) < n_samples:
            print(f"  时间信息不足或数据量不足，进行简单随机抽样")
            if len(df_with_time) >= n_samples:
                return df_with_time.sample(n=n_samples, random_state=self.random_seed)
            else:
                return df_with_time.copy()

        # 获取月份分布
        month_counts = df_with_time['month'].value_counts().sort_index()
        total_count = len(df_with_time)

        print(f"  各月份数据分布:")
        for month, count in month_counts.items():
            percentage = count / total_count * 100
            print(f"    月份 {month}: {count} 条 ({percentage:.1f}%)")

        # 计算各月份应抽取的样本量（按比例分配）
        month_samples = {}
        for month, count in month_counts.items():
            proportion = count / total_count
            month_samples[month] = int(n_samples * proportion)

        # 调整样本量，确保总数正确
        current_total = sum(month_samples.values())
        if current_total != n_samples:
            diff = n_samples - current_total
            print(f"  样本量调整: 当前{current_total}，目标{n_samples}，差值{diff}")

            # 在数据最多的月份调整
            largest_month = max(month_counts.items(), key=lambda x: x[1])[0]
            month_samples[largest_month] += diff

        print(f"  各月份抽样目标:")
        for month, target in sorted(month_samples.items()):
            available = month_counts.get(month, 0)
            print(f"    月份 {month}: 目标 {target} 条 (可用 {available} 条)")

        # 按月抽样
        sampled_dfs = []
        for month, target in month_samples.items():
            if target > 0:
                month_df = df_with_time[df_with_time['month'] == month]
                available = len(month_df)

                if available >= target:
                    # 在月份内随机抽样
                    sampled_month = month_df.sample(n=target, random_state=self.random_seed)
                    sampled_dfs.append(sampled_month)
                    print(f"    月份 {month}: 成功抽取 {target} 条")
                elif available > 0:
                    # 数据不足，抽取全部
                    sampled_dfs.append(month_df.copy())
                    print(f"    月份 {month}: 数据不足，抽取全部 {available} 条")
                else:
                    print(f"    月份 {month}: 无可用数据")

        # 合并抽样结果
        if sampled_dfs:
            result = pd.concat(sampled_dfs, ignore_index=True)
            print(f"  总抽样结果: {len(result)} 条")

            # 验证月份分布
            result_month_counts = result['month'].value_counts().sort_index()
            print(f"  抽样结果月份分布:")
            for month, count in result_month_counts.items():
                percentage = count / len(result) * 100
                print(f"    月份 {month}: {count} 条 ({percentage:.1f}%)")

            # 移除临时列
            columns_to_drop = ['datetime', 'month', 'weekday']
            columns_to_drop = [col for col in columns_to_drop if col in result.columns]
            result = result.drop(columns=columns_to_drop)

            return result

        else:
            print(f"  警告: 未能抽取任何样本，返回空数据框")
            return pd.DataFrame()

    def load_and_sample_all(self, output_dir='sampled_data'):
        """
        加载所有文件并进行分层抽样

        参数：
        output_dir: 输出目录

        返回：
        抽样结果字典
        """
        print("=" * 60)
        print("开始加载数据并进行分层抽样")
        print("=" * 60)

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        sampling_results = {}

        for category, target_n in self.sampling_plan.items():
            print(f"\n处理: {category}")
            print("-" * 40)

            file_path = self.file_mapping[category]

            # 检查文件是否存在
            if not os.path.exists(file_path):
                print(f"  文件不存在: {file_path}")
                sampling_results[category] = pd.DataFrame()
                continue

            try:
                # 读取Excel文件
                print(f"  读取文件: {file_path}")
                df = pd.read_excel(file_path)

                # 显示基本信息
                print(f"  数据形状: {df.shape}")
                print(f"  列名: {list(df.columns)}")

                # 检查前几行数据
                print(f"  前3行示例:")
                for i in range(min(3, len(df))):
                    # 显示文本内容（如果有的话）
                    text_cols = ['标题', '内容', '全部内容', 'text']
                    for col in text_cols:
                        if col in df.columns and pd.notna(df[col].iloc[i]):
                            preview = str(df[col].iloc[i])[:100]
                            print(f"    第{i + 1}行 {col}: {preview}...")
                            break

                # 执行时间分层抽样
                sampled_df = self.time_stratified_sampling(df, target_n)

                # 添加来源标识
                sampled_df['data_source'] = category
                sampled_df['sampling_date'] = datetime.now().strftime('%Y-%m-%d')
                sampled_df['sampling_method'] = 'time_stratified'

                # 保存结果
                sampling_results[category] = sampled_df

                # 保存到文件
                if not sampled_df.empty:
                    output_path = os.path.join(output_dir, f'{category}_sampled.xlsx')
                    sampled_df.to_excel(output_path, index=False)
                    print(f"  已保存: {output_path} ({len(sampled_df)} 条)")
                else:
                    print(f"  警告: {category} 抽样结果为空")

            except Exception as e:
                print(f"  处理失败: {e}")
                sampling_results[category] = pd.DataFrame()

        # 合并所有抽样结果
        self.combine_all_samples(sampling_results, output_dir)

        # 生成抽样报告
        self.generate_sampling_report(sampling_results, output_dir)

        return sampling_results

    def combine_all_samples(self, sampling_results, output_dir):
        """
        合并所有抽样结果

        参数：
        sampling_results: 抽样结果字典
        output_dir: 输出目录
        """
        print(f"\n{'=' * 60}")
        print("合并所有抽样结果")
        print(f"{'=' * 60}")

        all_samples = []
        total_count = 0

        for category, df in sampling_results.items():
            if not df.empty:
                all_samples.append(df)
                count = len(df)
                total_count += count
                print(f"{category}: {count} 条")

        if all_samples:
            combined_df = pd.concat(all_samples, ignore_index=True)
            combined_path = os.path.join(output_dir, 'all_sampled_data.xlsx')
            combined_df.to_excel(combined_path, index=False)

            print(f"\n总计抽样: {total_count} 条")
            print(f"合并数据已保存: {combined_path}")

            # 显示各类别分布
            if 'data_source' in combined_df.columns:
                source_dist = combined_df['data_source'].value_counts()
                print(f"\n各类别抽样数量分布:")
                for source, count in source_dist.items():
                    print(f"  {source}: {count} 条")

            return combined_df
        else:
            print("警告: 没有可合并的数据")
            return pd.DataFrame()

    def generate_sampling_report(self, sampling_results, output_dir):
        """
        生成抽样报告

        参数：
        sampling_results: 抽样结果字典
        output_dir: 输出目录
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("苏超研究数据分层抽样报告")
        report_lines.append("=" * 80)
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"随机种子: {self.random_seed}")
        report_lines.append("")

        report_lines.append("【抽样方案】")
        for category, target in self.sampling_plan.items():
            actual = len(sampling_results[category]) if category in sampling_results else 0
            report_lines.append(f"{category}: 目标{target}条，实际{actual}条")

        report_lines.append("")
        report_lines.append("【抽样方法】")
        report_lines.append("1. 时间分层抽样：按月份进行分层，确保时间代表性")
        report_lines.append("2. 比例分配：各月份按数据量比例分配样本量")
        report_lines.append("3. 随机抽样：在各月份内随机抽取样本")
        report_lines.append("")

        report_lines.append("【数据文件】")
        for category, file_path in self.file_mapping.items():
            exists = "存在" if os.path.exists(file_path) else "不存在"
            report_lines.append(f"{category}: {file_path} ({exists})")

        report_lines.append("")
        report_lines.append("【抽样结果统计】")
        total_sampled = 0
        for category, df in sampling_results.items():
            if not df.empty:
                count = len(df)
                total_sampled += count

                # 尝试分析时间分布
                time_col = self.detect_time_column(df)
                if time_col:
                    try:
                        df['datetime'] = pd.to_datetime(df[time_col], errors='coerce')
                        months = df['datetime'].dt.month.dropna().unique()
                        if len(months) > 0:
                            report_lines.append(f"{category}: {count}条，覆盖月份: {sorted(months)}")
                        else:
                            report_lines.append(f"{category}: {count}条")
                    except:
                        report_lines.append(f"{category}: {count}条")
                else:
                    report_lines.append(f"{category}: {count}条")

        report_lines.append(f"\n总计抽样数据: {total_sampled} 条")
        report_lines.append("=" * 80)

        # 保存报告
        report_path = os.path.join(output_dir, 'sampling_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        # 打印报告
        print(f"\n{'=' * 80}")
        print("抽样报告")
        print(f"{'=' * 80}")
        print('\n'.join(report_lines))
        print(f"{'=' * 80}")
        print(f"详细报告已保存到: {report_path}")


def quick_sampling_check():
    """
    快速抽样检查：验证代码是否能够正确读取和抽样
    """
    print("快速抽样检查")
    print("=" * 60)

    # 检查文件是否存在
    required_files = [
        'BY大模型情感分析-微博-官方媒体.xlsx',
        'BY大模型情感分析-微博-意见领袖.xlsx',
        'BY大模型情感分析-微博-普通网民.xlsx',
        'BY大模型情感分析-抖音-官方媒体.xlsx',
        'BY大模型情感分析-抖音-意见领袖.xlsx',
        'BY大模型情感分析-抖音-普通网民.xlsx'
    ]

    print("检查数据文件:")
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} (文件不存在)")

    # 尝试读取一个文件测试
    test_file = required_files[0]
    if os.path.exists(test_file):
        print(f"\n测试读取文件: {test_file}")
        try:
            df = pd.read_excel(test_file)
            print(f"  成功读取，数据形状: {df.shape}")
            print(f"  列名: {list(df.columns)}")

            # 检查时间列
            sampler = TimeStratifiedSampler()
            time_col = sampler.detect_time_column(df)
            if time_col:
                print(f"  检测到时间列: {time_col}")

                # 测试时间解析
                df_with_time = sampler.parse_time_info(df, time_col)
                if 'month' in df_with_time.columns:
                    months = df_with_time['month'].dropna().unique()
                    print(f"  覆盖月份: {sorted(months)}")
            else:
                print(f"  未检测到时间列")
        except Exception as e:
            print(f"  读取失败: {e}")
    else:
        print(f"\n测试文件不存在，无法进行快速检查")

    print(f"\n{'=' * 60}")
    print("快速检查完成")
    print("如需执行完整抽样，请运行主抽样函数")


def interactive_sampling():
    """
    交互式抽样：允许用户调整参数
    """
    print("苏超研究数据分层抽样系统")
    print("=" * 60)

    # 设置随机种子
    seed_input = input("请输入随机种子 (默认42): ").strip()
    seed = int(seed_input) if seed_input.isdigit() else 42

    # 初始化抽样器
    sampler = TimeStratifiedSampler(random_seed=seed)

    # 显示抽样方案
    print(f"\n当前抽样方案 (方案A - 标准研究方案):")
    for category, target in sampler.sampling_plan.items():
        print(f"  {category}: {target} 条")

    # 询问是否调整抽样量
    adjust = input("\n是否调整抽样量? (y/n, 默认n): ").strip().lower()
    if adjust == 'y':
        print("\n请输入新的抽样量 (输入0保持原样):")
        for category in sampler.sampling_plan.keys():
            new_target = input(f"  {category} (原{sampler.sampling_plan[category]}): ").strip()
            if new_target.isdigit():
                new_target = int(new_target)
                if new_target > 0:
                    sampler.sampling_plan[category] = new_target

    # 设置输出目录
    output_dir = input(f"\n请输入输出目录 (默认'sampled_data'): ").strip()
    if not output_dir:
        output_dir = 'sampled_data'

    # 确认开始抽样
    print(f"\n抽样配置:")
    print(f"  随机种子: {seed}")
    print(f"  输出目录: {output_dir}")
    print(f"  抽样方案:")
    for category, target in sampler.sampling_plan.items():
        print(f"    {category}: {target} 条")

    confirm = input("\n是否开始抽样? (y/n): ").strip().lower()
    if confirm == 'y':
        print(f"\n开始抽样...")
        results = sampler.load_and_sample_all(output_dir)

        if results:
            print(f"\n抽样完成!")
            print(f"结果保存在: {output_dir}")
        else:
            print(f"\n抽样失败!")
    else:
        print(f"\n已取消抽样")


def batch_sampling_example():
    """
    批量抽样示例：演示不同时间分层策略
    """
    print("批量抽样示例")
    print("=" * 60)

    # 测试不同的随机种子
    seeds = [42, 123, 456]

    for seed in seeds:
        print(f"\n使用随机种子: {seed}")
        print("-" * 40)

        sampler = TimeStratifiedSampler(random_seed=seed)

        # 修改输出目录
        output_dir = f'sampled_data_seed_{seed}'

        # 执行抽样
        results = sampler.load_and_sample_all(output_dir)

        # 统计结果
        total = sum(len(df) for df in results.values() if not df.empty)
        print(f"总计抽样: {total} 条")


# 主函数
def main():
    """
    主函数：执行完整抽样流程
    """
    print("苏超研究数据分层抽样系统")
    print("=" * 60)
    print("选择模式:")
    print("1. 完整抽样 (使用方案A，标准研究方案)")
    print("2. 交互式抽样 (自定义参数)")
    print("3. 快速检查 (验证文件和数据)")
    print("4. 批量抽样示例 (测试不同参数)")

    choice = input("\n请输入选择 (1/2/3/4): ").strip()

    if choice == "2":
        interactive_sampling()
    elif choice == "3":
        quick_sampling_check()
    elif choice == "4":
        batch_sampling_example()
    else:
        # 默认执行完整抽样
        print(f"\n执行完整抽样 (方案A)...")

        # 初始化抽样器
        sampler = TimeStratifiedSampler(random_seed=42)

        # 执行抽样
        results = sampler.load_and_sample_all('sampled_data')

        if results:
            # 显示最终统计
            total_sampled = 0
            empty_categories = []

            print(f"\n{'=' * 60}")
            print("抽样完成! 最终统计:")
            print(f"{'=' * 60}")

            for category, df in results.items():
                count = len(df)
                total_sampled += count

                if count > 0:
                    print(f"{category}: {count} 条")
                else:
                    empty_categories.append(category)

            print(f"\n总计抽样: {total_sampled} 条")

            if empty_categories:
                print(f"警告: 以下类别抽样为空: {', '.join(empty_categories)}")

            print(f"\n结果文件保存在: sampled_data/")
            print("1. 各单独类别抽样文件: *_sampled.xlsx")
            print("2. 合并数据: all_sampled_data.xlsx")
            print("3. 抽样报告: sampling_report.txt")
            print(f"{'=' * 60}")


# 直接运行快速抽样测试
def quick_run():
    """
    快速运行：直接执行完整抽样
    """
    print("快速运行苏超数据抽样...")
    print("=" * 60)

    # 初始化抽样器
    sampler = TimeStratifiedSampler(random_seed=42)

    # 执行抽样
    results = sampler.load_and_sample_all('sampled_data')

    return results


if __name__ == "__main__":
    # 如果直接运行脚本，执行主函数
    main()

    # 或者取消下面一行的注释，直接快速运行
    # quick_run()