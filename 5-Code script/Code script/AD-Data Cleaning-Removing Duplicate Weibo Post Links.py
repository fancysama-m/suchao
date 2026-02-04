import pandas as pd


def remove_duplicates_preserve_format(input_file, output_file):
    try:
        # 1. 读取数据（指定列为字符串类型，防止科学计数法）
        dtype_dict = {
            'mid': 'str',  # 强制转为文本格式
            'uid': 'str',  # 强制转为文本格式
            'mblogid': 'str'
        }
        df = pd.read_excel(input_file, dtype=dtype_dict)

        # 2. 删除不需要的列（可选）
        if '累计转赞评' in df.columns:
            df = df.drop(columns=['累计转赞评'])

        # 3. 处理发布时间（确保正确排序）
        df['发布时间'] = pd.to_datetime(df['发布时间'])

        # 4. 定义去重比较列（排除发布时间）
        compare_columns = [col for col in df.columns if col != '发布时间']

        # 5. 按发布时间排序并去重
        df_cleaned = (
            df.sort_values('发布时间')
            .drop_duplicates(subset=compare_columns, keep='first')
            .sort_index()  # 恢复原始顺序
        )

        # 6. 保存时确保完整显示长数字
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            df_cleaned.to_excel(writer, index=False)

            # 获取Excel工作表对象
            worksheet = writer.sheets['Sheet1']

            # 将mid/uid列设置为文本格式（防止科学计数法）
            for col in ['mid', 'uid']:
                if col in df_cleaned.columns:
                    col_idx = df_cleaned.columns.get_loc(col)  # 获取列索引
                    for cell in worksheet[worksheet.cell(row=1, column=col_idx + 1).column_letter]:
                        cell.number_format = '@'  # Excel文本格式代码

        print(f"去重完成！原始记录数: {len(df)}，去重后: {len(df_cleaned)}")
        print(f"已确保：mid/uid以完整数字格式保存")

    except Exception as e:
        print(f"错误: {str(e)}")


# 修改为完整路径
input_file = r"D:\研究生阶段课程作业\研一下学期\已完成 网络舆情分析\期末作业\2次数据-微博-三方议程合并.xlsx"
output_file = r"D:\研究生阶段课程作业\研一下学期\已完成 网络舆情分析\期末作业\2次数据-微博-三方议程合并-去重后.xlsx"
remove_duplicates_preserve_format(input_file, output_file)