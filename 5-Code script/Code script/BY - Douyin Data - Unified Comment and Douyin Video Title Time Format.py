import pandas as pd
from datetime import datetime


def unify_time_format_specific_sheet(file_path, output_path, target_sheet_name="Sheet1"):
    """
    统一Excel文件中特定sheet的created_time列的时间格式

    参数:
    file_path: 输入文件路径
    output_path: 输出文件路径
    target_sheet_name: 需要处理的sheet名称
    """

    # 读取所有sheet的名称
    all_sheets = pd.ExcelFile(file_path).sheet_names
    print(f"找到以下sheet: {all_sheets}")

    # 创建一个ExcelWriter对象，用于写入多个sheet
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:

        # 处理每个sheet
        for sheet_name in all_sheets:
            print(f"正在处理sheet: {sheet_name}")

            if sheet_name == target_sheet_name:
                # 处理目标sheet
                df = pd.read_excel(file_path, sheet_name=sheet_name)

                def format_time(time_str):
                    """
                    将时间字符串统一为YYYY-MM-DD HH:MM:SS格式
                    """
                    if pd.isna(time_str) or time_str == '':
                        return time_str

                    # 尝试不同的时间格式
                    try:
                        # 处理YYYY-MM-DD HH:MM:SS格式
                        if '-' in str(time_str) and ':' in str(time_str):
                            dt = datetime.strptime(str(time_str), '%Y-%m-%d %H:%M:%S')
                            return dt.strftime('%Y-%m-%d %H:%M:%S')
                        # 处理YYYY/MM/DD HH:MM:SS格式
                        elif '/' in str(time_str) and ':' in str(time_str):
                            dt = datetime.strptime(str(time_str), '%Y/%m/%d %H:%M:%S')
                            return dt.strftime('%Y-%m-%d %H:%M:%S')
                        else:
                            # 其他格式直接返回
                            return str(time_str)
                    except ValueError as e:
                        # 如果解析失败，返回原始值
                        print(f"无法解析时间格式: {time_str}, 错误: {e}")
                        return time_str

                # 应用格式化函数到created_time列
                df['created_time'] = df['created_time'].apply(format_time)

                # 将处理后的数据写入新文件
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                print(f"已处理并保存sheet: {sheet_name}")

            else:
                # 对于非目标sheet，直接复制原始数据
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                print(f"已复制sheet: {sheet_name} (未处理)")

    print(f"处理完成! 文件已保存至: {output_path}")


# 使用示例
if __name__ == "__main__":
    input_file = "11整理-抖音-意见领袖.xlsx"
    output_file = "11整理-抖音-意见领袖-时间格式统一.xlsx"

    unify_time_format_specific_sheet(input_file, output_file)