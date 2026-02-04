import pandas as pd
from datetime import datetime
import re

def unify_time_format(file_path, output_path):
    """
    统一Excel文件中created_time列的时间格式
    
    参数:
    file_path: 输入文件路径
    output_path: 输出文件路径
    """
    # 读取Excel文件
    df = pd.read_excel(file_path)
    
    def format_time(time_str):
        """
        将时间字符串统一为YYYY-MM-DD HH:MM:SS格式
        支持处理中文日期格式如"记者采访\n\n2025年10月30日 08:28"
        """
        if pd.isna(time_str) or time_str == '':
            return time_str
        
        # 转换为字符串类型
        time_str = str(time_str).strip()
        
        # 1. 先尝试提取中文日期格式
        # 正则表达式匹配"YYYY年MM月DD日 HH:MM"或"YYYY年MM月DD日 HH:MM:SS"
        chinese_date_pattern = r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*(\d{1,2}:\d{1,2}(?::\d{1,2})?)'
        match = re.search(chinese_date_pattern, time_str)
        
        if match:
            try:
                year, month, day, time_part = match.groups()
                # 标准化月、日、时间格式
                month = month.zfill(2)
                day = day.zfill(2)
                
                # 处理时间部分
                if ':' in time_part:
                    time_parts = time_part.split(':')
                    if len(time_parts) == 2:
                        # 只有时:分，添加秒
                        hour = time_parts[0].zfill(2)
                        minute = time_parts[1].zfill(2)
                        time_part = f"{hour}:{minute}:00"
                    elif len(time_parts) == 3:
                        # 有时:分:秒
                        hour = time_parts[0].zfill(2)
                        minute = time_parts[1].zfill(2)
                        second = time_parts[2].zfill(2)
                        time_part = f"{hour}:{minute}:{second}"
                
                formatted_time = f"{year}-{month}-{day} {time_part}"
                dt = datetime.strptime(formatted_time, '%Y-%m-%d %H:%M:%S')
                return dt.strftime('%Y-%m-%d %H:%M:%S')
            except ValueError as e:
                print(f"解析中文日期格式失败: {time_str}, 错误: {e}")
                # 如果解析失败，继续尝试其他格式
        
        # 2. 处理其他已知格式
        try:
            # 处理YYYY-MM-DD HH:MM:SS格式
            if '-' in time_str and ':' in time_str:
                # 尝试多种格式
                for fmt in ['%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M']:
                    try:
                        dt = datetime.strptime(time_str, fmt)
                        return dt.strftime('%Y-%m-%d %H:%M:%S')
                    except ValueError:
                        continue
            
            # 处理YYYY/MM/DD HH:MM:SS格式
            elif '/' in time_str and ':' in time_str:
                for fmt in ['%Y/%m/%d %H:%M:%S', '%Y/%m/%d %H:%M']:
                    try:
                        dt = datetime.strptime(time_str, fmt)
                        return dt.strftime('%Y-%m-%d %H:%M:%S')
                    except ValueError:
                        continue
            
            # 处理YYYY年MM月DD日格式（没有时间部分）
            elif '年' in time_str and '月' in time_str and '日' in time_str:
                chinese_date_only = re.search(r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日', time_str)
                if chinese_date_only:
                    year, month, day = chinese_date_only.groups()
                    formatted_date = f"{year}-{month.zfill(2)}-{day.zfill(2)} 00:00:00"
                    dt = datetime.strptime(formatted_date, '%Y-%m-%d %H:%M:%S')
                    return dt.strftime('%Y-%m-%d %H:%M:%S')
        
        except ValueError:
            pass
        
        # 3. 如果以上都失败，尝试直接解析为datetime（pandas可能能处理）
        try:
            dt = pd.to_datetime(time_str)
            return dt.strftime('%Y-%m-%d %H:%M:%S')
        except:
            # 如果所有解析都失败，返回原始值并记录警告
            print(f"无法解析时间格式: {time_str}")
            return time_str
    
    # 应用格式化函数到created_time列
    if 'created_time' in df.columns:
        df['created_time'] = df['created_time'].apply(format_time)
    else:
        print("警告: 数据框中没有 'created_time' 列")
    
    # 保存到新文件
    df.to_excel(output_path, index=False)
    print(f"时间格式统一完成，文件已保存至: {output_path}")
    print(f"处理了 {len(df)} 条记录")


# 使用示例
if __name__ == "__main__":
    # 修改为完整路径
    input_file = r"D:\研究生阶段课程作业\研一下学期\已完成 网络舆情分析\期末作业\1.0博文下评论合集.xlsx"
    output_file = r"D:\研究生阶段课程作业\研一下学期\已完成 网络舆情分析\期末作业\1.0博文下评论合集-1时间格式统一.xlsx"
    
    unify_time_format(input_file, output_file)