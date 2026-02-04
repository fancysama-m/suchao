import pandas as pd
import os


def organize_douyin_data():
    # 读取三个Excel文件
    public_df = pd.read_excel('1抖音话题下方视频链接-时间格式统一后.xlsx')
    official_df = pd.read_excel('11整理-抖音-官方.xlsx')
    opinion_df = pd.read_excel('11整理-抖音-意见领袖.xlsx')

    # 读取原始数据后先删除空行
    public_df = public_df.dropna(how='all').reset_index(drop=True)
    official_df = official_df.dropna(how='all').reset_index(drop=True)
    opinion_df = opinion_df.dropna(how='all').reset_index(drop=True)

    # 删除所有列都为空的空行后，再删除"博主"列为空的行
    public_df = public_df.dropna(subset=['博主']).reset_index(drop=True)
    official_df = official_df.dropna(subset=['博主']).reset_index(drop=True)
    opinion_df = opinion_df.dropna(subset=['博主']).reset_index(drop=True)

    # 获取三个表格中的博主名称集合
    public_bloggers = set(public_df['博主'])
    official_bloggers = set(official_df['博主'])
    opinion_bloggers = set(opinion_df['博主'])

    print(f"公众议程博主数量: {len(public_bloggers)}")
    print(f"官方博主数量: {len(official_bloggers)}")
    print(f"意见领袖博主数量: {len(opinion_bloggers)}")

    # 找出在公众议程中出现，同时在官方或意见领袖中出现的博主
    bloggers_in_public_and_official = public_bloggers & official_bloggers
    bloggers_in_public_and_opinion = public_bloggers & opinion_bloggers

    print(f"同时在公众议程和官方中出现的博主: {bloggers_in_public_and_official}")
    print(f"同时在公众议程和意见领袖中出现的博主: {bloggers_in_public_and_opinion}")

    # 从公众议程中提取需要移动的数据
    # 移动到官方的数据
    if bloggers_in_public_and_official:
        move_to_official = public_df[public_df['博主'].isin(bloggers_in_public_and_official)]
        # 合并到官方表格
        official_final = pd.concat([official_df, move_to_official], ignore_index=True)
    else:
        official_final = official_df.copy()

    # 移动到意见领袖的数据
    if bloggers_in_public_and_opinion:
        move_to_opinion = public_df[public_df['博主'].isin(bloggers_in_public_and_opinion)]
        # 合并到意见领袖表格
        opinion_final = pd.concat([opinion_df, move_to_opinion], ignore_index=True)
    else:
        opinion_final = opinion_df.copy()

    # 从公众议程中删除已移动的数据
    bloggers_to_remove = bloggers_in_public_and_official | bloggers_in_public_and_opinion
    if bloggers_to_remove:
        public_final = public_df[~public_df['博主'].isin(bloggers_to_remove)]
    else:
        public_final = public_df.copy()

    # 在保存前再次删除空行，确保最终文件没有空行
    public_final = public_final.dropna(how='all').reset_index(drop=True)
    official_final = official_final.dropna(how='all').reset_index(drop=True)
    opinion_final = opinion_final.dropna(how='all').reset_index(drop=True)

    # 再次确保"博主"列没有空值
    public_final = public_final.dropna(subset=['博主']).reset_index(drop=True)
    official_final = official_final.dropna(subset=['博主']).reset_index(drop=True)
    opinion_final = opinion_final.dropna(subset=['博主']).reset_index(drop=True)

    # 保存整理后的表格
    public_final.to_excel('1抖音话题下方视频链接-时间格式统一后-已区分三方主体剩下公众.xlsx', index=False)
    official_final.to_excel('12整理-抖音-官方.xlsx', index=False)
    opinion_final.to_excel('12整理-抖音-意见领袖.xlsx', index=False)

    # 输出统计信息
    print(f"\n整理完成！")
    print(f"整理后公众议程数据量: {len(public_final)} 行")
    print(f"整理后官方数据量: {len(official_final)} 行")
    print(f"整理后意见领袖数据量: {len(opinion_final)} 行")

    # 输出删除的空行数量
    original_public = pd.read_excel('1抖音话题下方视频链接-时间格式统一后.xlsx')
    original_official = pd.read_excel('11整理-抖音-官方.xlsx')
    original_opinion = pd.read_excel('11整理-抖音-意见领袖.xlsx')

    # 计算原始数据中的空行数量
    empty_rows_original_public = original_public.isnull().all(axis=1).sum()
    empty_rows_original_official = original_official.isnull().all(axis=1).sum()
    empty_rows_original_opinion = original_opinion.isnull().all(axis=1).sum()

    # 计算博主列为空的行数
    empty_blogger_public = original_public['博主'].isnull().sum()
    empty_blogger_official = original_official['博主'].isnull().sum()
    empty_blogger_opinion = original_opinion['博主'].isnull().sum()

    print(f"\n删除的空行数量:")
    print(f"公众议程: {empty_rows_original_public} 行全空行, {empty_blogger_public} 行博主列为空")
    print(f"官方: {empty_rows_original_official} 行全空行, {empty_blogger_official} 行博主列为空")
    print(f"意见领袖: {empty_rows_original_opinion} 行全空行, {empty_blogger_opinion} 行博主列为空")

    return public_final, official_final, opinion_final


# 运行函数
if __name__ == "__main__":
    # 检查文件是否存在
    required_files = [
        '1抖音话题下方视频链接-时间格式统一后.xlsx',
        '11整理-抖音-官方.xlsx',
        '11整理-抖音-意见领袖.xlsx'
    ]

    missing_files = [f for f in required_files if not os.path.exists(f)]

    if missing_files:
        print(f"错误：以下文件不存在：{missing_files}")
        print("请确保所有文件都在当前目录下")
    else:
        public_final, official_final, opinion_final = organize_douyin_data()

        # 显示移动的数据详情
        print("\n=== 移动数据详情 ===")

        # 读取原始数据进行比较
        original_public = pd.read_excel('1抖音话题下方视频链接-时间格式统一后.xlsx')
        original_official = pd.read_excel('11整理-抖音-官方.xlsx')
        original_opinion = pd.read_excel('11整理-抖音-意见领袖.xlsx')

        # 删除原始数据中的空行以便准确比较
        original_public_clean = original_public.dropna(how='all').dropna(subset=['博主']).reset_index(drop=True)
        original_official_clean = original_official.dropna(how='all').dropna(subset=['博主']).reset_index(drop=True)
        original_opinion_clean = original_opinion.dropna(how='all').dropna(subset=['博主']).reset_index(drop=True)

        moved_to_official = len(official_final) - len(original_official_clean)
        moved_to_opinion = len(opinion_final) - len(original_opinion_clean)

        print(f"移动到官方表格的数据量: {moved_to_official} 行")
        print(f"移动到意见领袖表格的数据量: {moved_to_opinion} 行")
        print(f"公众议程表格剩余数据量: {len(public_final)} 行")