import pandas as pd
import os

def organize_weibo_data():
    # 定义基础路径
    base_path = r"D:\研究生阶段课程作业\研一下学期\已完成 网络舆情分析\期末作业"
    
    print(f"脚本所在目录: {os.path.dirname(os.path.abspath(__file__))}")
    print(f"当前工作目录: {os.getcwd()}")
    print(f"基础路径: {base_path}")
    
    # 定义输入文件路径
    opinion_leader_file = os.path.join(base_path, 'BY人工-微博用户分类_本地分析_全部数据_意见领袖用户博文.xlsx')
    official_file = os.path.join(base_path, 'BY人工-微博用户分类_本地分析_全部数据_官方类用户博文.xlsx')
    ordinary_user_file = os.path.join(base_path, 'BY人工-微博用户分类_本地分析_全部数据_普通网民用户博文.xlsx')
    
    print(f"\n检查输入文件是否存在:")
    for file_path, file_name in [
        (opinion_leader_file, '意见领袖数据文件'),
        (official_file, '官方类用户数据文件'),
        (ordinary_user_file, '普通网民数据文件')
    ]:
        exists = os.path.exists(file_path)
        print(f"  {file_name}: {file_path} - {'存在' if exists else '不存在'}")
        if not exists:
            print(f"    错误: {file_name}不存在!")
            # 尝试在脚本目录查找
            script_dir = os.path.dirname(os.path.abspath(__file__))
            alt_path = os.path.join(script_dir, os.path.basename(file_path))
            print(f"    尝试在脚本目录查找: {alt_path}")
            if os.path.exists(alt_path):
                print(f"    在脚本目录找到文件!")
            else:
                print(f"    脚本目录中也未找到该文件")
    
    # 检查文件是否存在
    for file_path, file_name in [
        (opinion_leader_file, '意见领袖数据文件'),
        (official_file, '官方类用户数据文件'),
        (ordinary_user_file, '普通网民数据文件')
    ]:
        if not os.path.exists(file_path):
            print(f"\n错误: {file_name}不存在于路径: {file_path}")
            # 列出基础目录中的文件
            print(f"\n基础目录中的文件列表:")
            try:
                for f in os.listdir(base_path):
                    print(f"  - {f}")
            except:
                print(f"  无法列出目录内容")
            return
    
    # 读取三个Excel文件
    try:
        print(f"\n开始读取Excel文件...")
        opinion_leader_df = pd.read_excel(opinion_leader_file)
        official_df = pd.read_excel(official_file)
        ordinary_user_df = pd.read_excel(ordinary_user_file)
        
        print("原始数据读取成功！")
        print(f"意见领袖数据行数: {len(opinion_leader_df)}")
        print(f"官方类用户数据行数: {len(official_df)}")
        print(f"普通网民数据行数: {len(ordinary_user_df)}")
        
    except Exception as e:
        print(f"读取文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 获取意见领袖和官方类用户的昵称集合
    opinion_leader_nicknames = set(opinion_leader_df['个人昵称'].dropna())
    official_nicknames = set(official_df['个人昵称'].dropna())
    
    print(f"\n意见领袖昵称数量: {len(opinion_leader_nicknames)}")
    print(f"官方类用户昵称数量: {len(official_nicknames)}")
    
    # 找出普通网民中出现在意见领袖或官方类中的用户
    ordinary_nicknames = set(ordinary_user_df['个人昵称'].dropna())
    
    # 找到需要移动的用户
    move_to_opinion = ordinary_nicknames.intersection(opinion_leader_nicknames)
    move_to_official = ordinary_nicknames.intersection(official_nicknames)
    
    print(f"需要移动到意见领袖的用户数量: {len(move_to_opinion)}")
    print(f"需要移动到官方类的用户数量: {len(move_to_official)}")
    
    # 从普通网民数据中提取需要移动的数据
    move_opinion_data = ordinary_user_df[ordinary_user_df['个人昵称'].isin(move_to_opinion)].copy()
    move_official_data = ordinary_user_df[ordinary_user_df['个人昵称'].isin(move_to_official)].copy()
    
    # 从普通网民数据中删除这些行
    cleaned_ordinary_df = ordinary_user_df[
        ~ordinary_user_df['个人昵称'].isin(move_to_opinion.union(move_to_official))].copy()
    
    # 将数据添加到对应的数据框中
    # 合并到意见领袖数据
    final_opinion_df = pd.concat([opinion_leader_df, move_opinion_data], ignore_index=True)
    
    # 合并到官方类数据
    final_official_df = pd.concat([official_df, move_official_data], ignore_index=True)
    
    print("\n数据整理完成！")
    print(f"整理后意见领袖数据行数: {len(final_opinion_df)}")
    print(f"整理后官方类用户数据行数: {len(final_official_df)}")
    print(f"整理后普通网民数据行数: {len(cleaned_ordinary_df)}")
    
    # 保存整理后的文件
    try:
        # 创建输出目录（如果不存在）
        output_dir = os.path.join(base_path, '微博-整理后的三方议程数据')
        print(f"\n输出目录路径: {output_dir}")
        
        if not os.path.exists(output_dir):
            print(f"创建输出目录...")
            os.makedirs(output_dir)
            print(f"目录创建成功")
        else:
            print(f"输出目录已存在")
        
        # 定义输出文件路径
        ordinary_output = os.path.join(output_dir, '1微博评论合集-2时间格式统一后及合并三方主体.xlsx')
        official_output = os.path.join(output_dir, '1整理后-微博-官方类用户博文.xlsx')
        opinion_output = os.path.join(output_dir, '1整理后-微博-意见领袖用户博文.xlsx')
        
        print(f"\n保存文件到:")
        print(f"  普通网民文件: {ordinary_output}")
        print(f"  官方博文文件: {official_output}")
        print(f"  意见领袖文件: {opinion_output}")
        
        # 保存文件
        cleaned_ordinary_df.to_excel(ordinary_output, index=False)
        final_official_df.to_excel(official_output, index=False)
        final_opinion_df.to_excel(opinion_output, index=False)
        
        print(f"\n文件保存完成!")
        
        # 检查文件是否成功保存
        print(f"\n检查文件是否成功保存:")
        for file_path, file_name in [
            (ordinary_output, '普通网民文件'),
            (official_output, '官方博文文件'),
            (opinion_output, '意见领袖文件')
        ]:
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                print(f"  ✓ {file_name}: 存在 (大小: {file_size} 字节)")
            else:
                print(f"  ✗ {file_name}: 不存在!")
        
        # 显示移动的用户详情
        if len(move_to_opinion) > 0:
            print(f"\n移动到意见领袖的用户: {', '.join(move_to_opinion)}")
        if len(move_to_official) > 0:
            print(f"移动到官方类的用户: {', '.join(move_to_official)}")
        
        # 输出目录内容
        print(f"\n输出目录内容:")
        try:
            for item in os.listdir(output_dir):
                item_path = os.path.join(output_dir, item)
                if os.path.isfile(item_path):
                    size = os.path.getsize(item_path)
                    print(f"  - {item} ({size} 字节)")
                else:
                    print(f"  - {item}/ (目录)")
        except Exception as e:
            print(f"  无法列出目录内容: {e}")
        
        print(f"\n========== 操作完成 ==========")
        print(f"请在以下目录查找生成的文件:")
        print(f"  {output_dir}")
        
    except Exception as e:
        print(f"保存文件时出错: {e}")
        import traceback
        traceback.print_exc()

# 运行函数
if __name__ == "__main__":
    organize_weibo_data()