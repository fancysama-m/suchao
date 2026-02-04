import pandas as pd
import numpy as np
import random
from openpyxl import Workbook

# 读取数据（假设数据已加载为DataFrame）
data = pd.read_excel("第二次衰退阶段.xlsx")  # 替换为实际文件路径
comments = data["comment"].tolist()  # 评论列
total_samples = 93  # 起始阶段需抽样的数量

# --- 第一步：预标注少量种子数据（示例）---
# 实际使用时，建议人工标注100-200条作为种子数据，这里仅作演示
labeled_examples = [
    {"comment": "支持吴柳芳，都要走出一条路，退役了就不能靠自己吗？", "sentiment": "positive", "type": "long_text"},
    {"comment": "这次网友抵制椰壳是对的，风气坏了", "sentiment": "positive", "type": "text"},
    {"comment": "如果有更好的出路", "sentiment": "c", "type": "text"},
    {"comment": "[666][666][666]", "sentiment": "positive", "type": "emoji"},
    {"comment": "大家都要生活 合法合理 就尊重", "sentiment": "positive", "type": "text"},
    {"comment": "总遇到一个客观分析的了，良心有坚守的主持人", "sentiment": "positive", "type": "text"},
    {"comment": "运动员的身份为她助力了吗？", "sentiment": "positive", "type": "text"},
    {"comment": "管晨辰凭什么指责别人？", "sentiment": "negative", "type": "text"},
    {"comment": "想想为啥", "sentiment": "neutral", "type": "text"},
    {"comment": "确实是低质内容", "sentiment": "negative", "type": "text"},
    {"comment": "笑贫不笑娼的时代…", "sentiment": "negative", "type": "text"},
    {"comment": "下午看了三十几万，刚看了八十一了，，，原来真有天降横财", "sentiment": "neutral", "type": "text"},
    {"comment": "一不偷二不抢 为国家挣荣誉 为人民带欢乐", "sentiment": "positive", "type": "text"},
    {"comment": "马上去关注支持", "sentiment": "neutral", "type": "text"},
    {"comment": "关注了", "sentiment": "neutral", "type": "text"},
    {"comment": "谁不想过好日子！", "sentiment": "positive", "type": "text"},
    {"comment": "她应该可以值得更好的呀，干别的应该也能赚这么多钱", "sentiment": "neutral", "type": "text"},
    {"comment": "千万别惹体育界侯亮平！", "sentiment": "neutral", "type": "text"},
    {"comment": "就不能去当教练吗", "sentiment": "neutral", "type": "text"},
    {"comment": "完善保障机制很重要", "sentiment": "neutral", "type": "text"},
    {"comment": "所以现在在抖音上，资料不能按实写，需要隐瞒。", "sentiment": "neutral", "type": "text"},
    {"comment": "还记得魔都女排在中兴内部征婚论坛集体征婚，看看一米九的个子，没人敢联系[捂脸]", "sentiment": "neutral", "type": "long_text"},
    {"comment": "公约是什么", "sentiment": "neutral", "type": "text"},
    {"comment": "完善保障机制很重要", "sentiment": "neutral", "type": "text"},
    {"comment": "姑娘没有什么对不起，应该别人向你说声对不起。", "sentiment": "neutral", "type": "text"},
    {"comment": "他说的也是我们该反思的", "sentiment": "neutral", "type": "text"},
    {"comment": "吴是体操世界杯年度总冠军，也就是说当年一整年她就是那两个项目1姐", "sentiment": "neutral", "type": "text"},
    {"comment": "你以为广大网友是喜欢看这个才支持他吗？只是大部分普通人不想在人生路上被人站在道德制高点上指指点点", "sentiment": "neutral", "type": "long_text"},
    {"comment": "评论区大多数男的[捂脸][尬笑][尬笑][尬笑]", "sentiment": "neutral", "type": "text"},
    {"comment": "别人落难时，你可以不拉一把，但不落井下石，也是一种善良。", "sentiment": "neutral", "type": "text"},
    {"comment": "难评[听歌]", "sentiment": "neutral", "type": "text"},
    {"comment": "那俩字一眼看完绝对是荡～，嗯，懂得都懂", "sentiment": "neutral", "type": "text"},
    {"comment": "我不了解吴柳芳，但我了解798，12月要打公会赛了[看][看]", "sentiment": "neutral", "type": "text"},
    {"comment": "正面正能量的说 如果有一天自己的生计得不到保障。那谁能站出来维护我们的生计。为我们的生计发言助力呢", "sentiment": "neutral", "type": "long_text"},
    {"comment": "有人搭台，有人唱戏[捂脸]", "sentiment": "neutral", "type": "text"},
    {"comment": "798费尽心思没捧红，管晨辰一条评论给带红了", "sentiment": "neutral", "type": "text"},
    {"comment": "252万了", "sentiment": "neutral", "type": "text"},
    {"comment": "没法，冷门专业，为了生活，只有来当网红", "sentiment": "neutral", "type": "text"},
    {"comment": "资本已经在潜移默化改变这个社会", "sentiment": "neutral", "type": "text"},
    {"comment": "145[捂脸][捂脸][捂脸][捂脸]", "sentiment": "neutral", "type": "text"},
    {"comment": "啥路都可以走，为啥走这条[暗中观察]，挣钱快嘛[泣不成声]", "sentiment": "neutral", "type": "text"},
    {"comment": "一米四", "sentiment": "neutral", "type": "text"},
    {"comment": "三教九流谁又比谁高尚几分", "sentiment": "neutral", "type": "text"},
    {"comment": "这种人我不喜欢也不置可否[呲牙]", "sentiment": "neutral", "type": "text"},
    {"comment": "全红婵世界第一", "sentiment": "neutral", "type": "text"},
    {"comment": "嘴巴整过", "sentiment": "neutral", "type": "text"},
    {"comment": "事件营销，56入公司了，散了吧，能给你看的都是营销出来的", "sentiment": "neutral", "type": "text"},
    {"comment": "关她屁事，又不犯法，劳动者自食其力，有什么问题？", "sentiment": "neutral", "type": "text"},
    {"comment": "生活生活为了生活每个底层人都是一样", "sentiment": "neutral", "type": "text"},
    {"comment": "这个有啥，又不是现役得，有自己的生活", "sentiment": "neutral", "type": "text"},
    {"comment": "去搜一下吴艳妮走秀[看]", "sentiment": "neutral", "type": "text"},
    {"comment": "评论区的不用点开主页就知道性别", "sentiment": "neutral", "type": "text"},
    {"comment": "只要奖牌不和暴露的穿着出现在同一个画面里，还是能接受的[尬笑]", "sentiment": "neutral", "type": "text"},
    {"comment": "希望她早日脱单吧", "sentiment": "neutral", "type": "text"},
    {"comment": "看来体操冠军也不好过，这经济确实大环境不行[捂脸]", "sentiment": "neutral", "type": "text"},
    {"comment": "既得利益者去怼一个自力更生的人，还那么理所当然，这社会是怎么了", "sentiment": "neutral", "type": "text"},
    {"comment": "13年都退役了，现在都是十一年了，人家想干啥就干啥，咋还那么多人较劲呢", "sentiment": "neutral", "type": "text"},
    {"comment": "说她穿的性感，舞跳的也性感，我个人觉得那是因为中国的传统观念认为女子不能也不可以这么穿也不能跳这么性感的舞，如果这是在国外，是件稀松平常的事，中国的传统观念下这就是丧风败俗，哎，为了生活都很无奈！", "sentiment": "neutral", "type": "long_text"},
    {"comment": "无人扶我青云志，师妹助我上云巅！", "sentiment": "neutral", "type": "text"},
    {"comment": "想知道退役国家怎么安顿？", "sentiment": "neutral", "type": "text"},
    {"comment": "官媒？", "sentiment": "neutral", "type": "text"},
    {"comment": "即己退役，她人何必道德绑架！", "sentiment": "neutral", "type": "text"},
    {"comment": "也不想一下人家为什么要当主播，待遇好的话谁愿意为了碎银几两", "sentiment": "neutral", "type": "text"},
    {"comment": "良品铺子事情这么火不报道  别的事情闻着味就来了", "sentiment": "neutral", "type": "text"},
    {"comment": "不是不可以跳舞，是不要跟其他低级趣味的主播同流合污，毕竟也是做过世界冠军的，换个赛道玩玩不好吗？", "sentiment": "neutral", "type": "long_text"},
    {"comment": "如果国家给这些运动员的待遇很好，你觉得他们会这样吗？", "sentiment": "neutral", "type": "text"},
    {"comment": "前半生为国效力，不易，退役后国家应该供养！", "sentiment": "neutral", "type": "text"},
    {"comment": "全民价值观已经在潜移默化的发生改变，这是非常可怕的！", "sentiment": "neutral", "type": "text"},
    {"comment": "不知道这个世界咋了？虽然穿衣自由，但是实在穿衣得体的基础上吧[九转大肠]", "sentiment": "negative", "type": "text"},
    {"comment": "没办法就算是退役了也要注意形象", "sentiment": "negative", "type": "text"},
    {"comment": "直播没问题 但不能插边还打着国家队的旗号", "sentiment": "negative", "type": "text"},
    {"comment": "可是她的视频确实有点擦啊", "sentiment": "negative", "type": "text"},
    {"comment": "如果是自己亲人在公共平台上这样，心里是怎么想呢", "sentiment": "negative", "type": "text"},
    {"comment": "虽然男人都喜欢看美女，但那种毫无内容的扭屁股真的很低俗[泪奔][泪奔]", "sentiment": "negative", "type": "text"},
    {"comment": "还是不太适合，国家运动员都这样了，中国未来青少年价值观堪忧", "sentiment": "negative", "type": "text"},
    {"comment": "为啥都是一边倒 可以跳舞但不能色情啊 看抖音的还有很多未成年", "sentiment": "negative", "type": "text"},
    {"comment": "你们想让全中国的女性都这么干吗？这种事不说也就算了，竟然还公开支持，真是搞笑了", "sentiment": "negative", "type": "text"},
    {"comment": "已经到了笑贫不笑娼的年代了,不好评！", "sentiment": "negative", "type": "text"},
    {"comment": "公众人物穿qq内衣街边跳舞哈", "sentiment": "negative", "type": "text"},
    {"comment": "思想坏了，笑贫不笑娼", "sentiment": "negative", "type": "text"},
    {"comment": "看来这些网友挺支持这些开放性的，你要觉得好看，你家你家孩子也这么窜跳，你看你是啥感觉啥心情", "sentiment": "negative", "type": "long_text"},
    {"comment": "她怎么跳都行，人是自由的，别拉上国际队的噱头就好了。", "sentiment": "negative", "type": "text"},
    {"comment": "低俗", "sentiment": "negative", "type": "text"},
    {"comment": "这阴阳怪气的本事不是盖的", "sentiment": "negative", "type": "text"},
    {"comment": "有些人拿个奥运冠军就觉得自己是权威了，管好自己就行了", "sentiment": "negative", "type": "text"},
    {"comment": "本来就是低俗的人", "sentiment": "negative", "type": "text"},
    {"comment": "觉得两个都挺颠的[黑脸]", "sentiment": "negative", "type": "text"},
    {"comment": "如果违法了，请用法律来制裁，否则关你们锤子事，屁事多，你管人家的", "sentiment": "negative", "type": "text"},
    {"comment": "你一个新闻媒体今天才通网啊？", "sentiment": "negative", "type": "text"},
    {"comment": "刚看了一段直播，真的🤮…… 很难评", "sentiment": "negative", "type": "text"},
    {"comment": "看到评论的主页的[黑脸]", "sentiment": "negative", "type": "text"},
    {"comment": "我觉得没什么…但是穿情去内衣确实不太妥[捂脸]……", "sentiment": "negative", "type": "text"},
    {"comment": "真的有点low", "sentiment": "negative", "type": "text"},
    {"comment": "该说不说，毕竟公众人物，正能量的公众人物，行为举止确实要收着点，当然了，她自己肯定没有错，错就错在在她世界冠军，奥运冠军的身份", "sentiment": "negative", "type": "long_text"},
    {"comment": "这些低俗檫边网红主播直播麻烦严查严打严惩！别来影响年轻一代三观", "sentiment": "negative", "type": "text"},
    {"comment": "你管的着吗，哪凉快哪呆着去", "sentiment": "negative", "type": "text"},
    {"comment": "管晨辰，道德绑架。", "sentiment": "negative", "type": "text"},
    {"comment": "堕落", "sentiment": "negative", "type": "text"},
    {"comment": "[捂脸]21世纪，居然还有人留着长长的辫子。", "sentiment": "negative", "type": "text"},
    {"comment": "全民价值观已经在潜移默化的发生改变，这是非常可怕的！", "sentiment": "negative", "type": "text"},
    {"comment": "扭屁股可以的，注意尺度！还是人品问题", "sentiment": "negative", "type": "text"},
    {"comment": "离婚了，还要人家给他守节，这帮老爷的脸为啥那么大啊……", "sentiment": "negative", "type": "text"},
    {"comment": "一个体操一个杂技千万别沾，误人一辈子的行当", "sentiment": "negative", "type": "text"},
    {"comment": "对女生容错率真低啊", "sentiment": "negative", "type": "text"},
    {"comment": "当软色情开始被讨论是否合法时，女性进一步被物化也是难于避免，向下的自由不是自由。", "sentiment": "negative", "type": "long_text"},
    {"comment": "哦真的没必要，毕竟曾代表国家", "sentiment": "negative", "type": "text"},
    {"comment": "看来体操冠军也不好过，这经济确实大环境不行[捂脸]", "sentiment": "negative", "type": "text"},
    {"comment": "受不了评论区，0秒猜出什么样的人[捂脸]", "sentiment": "negative", "type": "text"},
    {"comment": "评论区的不用点开主页就知道性别", "sentiment": "negative", "type": "text"},
    {"comment": "嘶，这两人对话咋浓浓的茶味[泣不成声]", "sentiment": "negative", "type": "text"},
    {"comment": "我承认我说话难听。[黑脸][赞]先走了。", "sentiment": "negative", "type": "text"},
    {"comment": "管成晨长得像将军[尬笑]", "sentiment": "negative", "type": "text"},
    {"comment": "管晨晨双标王吗那不是", "sentiment": "negative", "type": "text"},
    {"comment": "但是好像把自己是体操队挂主页，真的不太好", "sentiment": "negative", "type": "text"},
    {"comment": "无语", "sentiment": "negative", "type": "text"},
    {"comment": "有些人真是服无聊。", "sentiment": "negative", "type": "text"},
    {"comment": "赤裸裸的道德绑架", "sentiment": "negative", "type": "text"},
    {"comment": "管管以为自己是谁，管的的太多", "sentiment": "negative", "type": "text"},
    {"comment": "做这类主播 最好不要用体操前运动员来称呼自己", "sentiment": "negative", "type": "text"},
    {"comment": "个人感觉确实不太好", "sentiment": "negative", "type": "text"},
    {"comment": "有完没完了？？推流个不停", "sentiment": "negative", "type": "text"},
    {"comment": "做自己想做的事", "sentiment": "positive", "type": "text"},
    {"comment": "冠军退役后都没有好的待遇，不能自己想办法赚钱吗？", "sentiment": "positive", "type": "text"},
    {"comment": "一不偷二不抢 为国家挣荣誉 为人民带欢乐", "sentiment": "positive", "type": "text"},
    {"comment": "不是，那人家不要赚钱生活么？运动员也是人啊", "sentiment": "positive", "type": "text"},
    {"comment": "关注了", "sentiment": "positive", "type": "text"},
    {"comment": "我王者拿个金牌都得发个朋友圈，人家世界杯金牌晒一晒很合理啊", "sentiment": "positive", "type": "text"},
    {"comment": "人家不违法法律，靠个人生活错在哪里", "sentiment": "positive", "type": "text"},
    {"comment": "那怎么啦？运动员退役后也要生活", "sentiment": "positive", "type": "text"},
    {"comment": "得奖了，以后不可以发出来分享吗？", "sentiment": "positive", "type": "text"},
    {"comment": "支持，很漂亮", "sentiment": "positive", "type": "text"},
    {"comment": "支持你加油", "sentiment": "positive", "type": "text"},
    {"comment": "真漂亮", "sentiment": "positive", "type": "text"},
    {"comment": "爱看", "sentiment": "positive", "type": "text"},
    {"comment": "支持吴柳芳，何错之有！", "sentiment": "positive", "type": "text"},
    {"comment": "没问题呀[赞]", "sentiment": "positive", "type": "text"},
    {"comment": "观众喜欢[鼓掌][鼓掌][鼓掌]", "sentiment": "positive", "type": "text"},
    {"comment": "没有对不起任何人", "sentiment": "positive", "type": "text"},
    {"comment": "真不知道对不起谁了[宕机][宕机]", "sentiment": "positive", "type": "text"},
    {"comment": "反正我喜欢看", "sentiment": "positive", "type": "text"},
    {"comment": "又不犯法", "sentiment": "positive", "type": "text"},
    {"comment": "但是每个人有自己的权利干自己想干的事啊", "sentiment": "positive", "type": "text"},
    {"comment": "说得太真实了，正能量主播[鼓掌][鼓掌][鼓掌][鼓掌][鼓掌][鼓掌][鼓掌]", "sentiment": "positive", "type": "text"},
    {"comment": "为什么要道歉[捂脸]搞不懂", "sentiment": "positive", "type": "text"},
    {"comment": "你没有对不起谁OK", "sentiment": "positive", "type": "text"},
    {"comment": "老百姓支持你，不需要你道歉", "sentiment": "positive", "type": "text"},
    {"comment": "[赞][赞][赞]", "sentiment": "positive", "type": "text"},
    {"comment": "靓  漂亮  好看", "sentiment": "positive", "type": "text"},
    {"comment": "我就支持这种健康美[赞]", "sentiment": "positive", "type": "text"},
    {"comment": "如果连美学都不能传播，那么世界存在的意义在哪[看]", "sentiment": "positive", "type": "text"},
    {"comment": "这咋的了，人家又没坑蒙拐骗", "sentiment": "positive", "type": "text"},
    {"comment": "中立、客观，这才是真正的正能量[赞]", "sentiment": "positive", "type": "text"},
    {"comment": "未经他人苦，莫劝他人善", "sentiment": "positive", "type": "text"},
    {"comment": "很真实 很单纯 很善良", "sentiment": "positive", "type": "text"},
    {"comment": "但是每个人有自己的权利干自己想干的事啊", "sentiment": "positive", "type": "text"},
    {"comment": "退役了。就是私人生活。管不着", "sentiment": "positive", "type": "text"},
    {"comment": "不偷不抢靠自己的颜值吃饭有啥不可的", "sentiment": "positive", "type": "text"},
    {"comment": "反正我喜欢看[呲牙]", "sentiment": "positive", "type": "text"},
    {"comment": "没违法犯罪，也没做违反道德的事，就跳跳舞咋啦[捂脸]。", "sentiment": "positive", "type": "text"},
    {"comment": "又没有伤天害理，违法乱纪，性感也是错吗？", "sentiment": "positive", "type": "text"},
    {"comment": "没问题啊！又没有违规。", "sentiment": "positive", "type": "text"},
    {"comment": "靠自己本事赚钱！不偷不抢有什么不妥。不要道德绑架，不是每个家庭都养的起冠军！", "sentiment": "positive", "type": "text"},
    {"comment": "果断关注！每一个为国争光而且又能自食其力的人才都值得尊重🫡", "sentiment": "positive", "type": "text"},
    {"comment": "在职为国争光，退役造福一方[强]", "sentiment": "positive", "type": "text"},
    {"comment": "自食其力 没有任何问题啊", "sentiment": "positive", "type": "text"},
    {"comment": "爱了爱了，太爱了", "sentiment": "positive", "type": "text"},
    {"comment": "[色][色][色][色][色][色][发呆][色]", "sentiment": "positive", "type": "emoji"},
    {"comment": "为生活没错，只要不违法就行[赞]", "sentiment": "positive", "type": "text"},
    {"comment": "没错，挺你[赞]", "sentiment": "positive", "type": "long_text"},
]
labeled_df = pd.DataFrame(labeled_examples)

# --- 第二步：自动分类未标注数据（基于规则）---
# 定义简单规则（实际项目建议用模型或人工标注）
def classify_comment(comment):
    comment = str(comment)  #确保comment是字符串
    # 情感倾向规则（示例）
    positive_keywords = ["支持", "加油", "理解", "没毛病", "荣耀"]
    negative_keywords = ["擦边", "低俗", "不合适", "批评", "丢脸"]
    
    if any(keyword in comment for keyword in positive_keywords):
        sentiment = "positive"
    elif any(keyword in comment for keyword in negative_keywords):
        sentiment = "negative"
    else:
        sentiment = "neutral"
    
    # 评论类型规则
    if len(comment) > 30:
        comment_type = "long_text"
    elif "[" in comment and "]" in comment:
        comment_type = "emoji"
    else:
        comment_type = "text"
    
    return sentiment, comment_type

# 应用分类规则到全部数据
data["sentiment"], data["type"] = zip(*data["comment"].apply(classify_comment))

# --- 第三步：分层抽样（修改部分）---
# 定义分层比例（保持不变）
stratify_ratios = {
    "sentiment": {"positive": 0.4, "negative": 0.3, "neutral": 0.3},
    "type": {"text": 0.6, "long_text": 0.2, "emoji": 0.2}
}


# 新增方法2的抽样函数
def balanced_stratified_sample(df, total):
    samples = []
    # 计算每层的精确数量
    for sentiment, s_ratio in stratify_ratios["sentiment"].items():
        for type_, t_ratio in stratify_ratios["type"].items():
            layer_size = int(total * s_ratio * t_ratio)
            layer_data = df[(df["sentiment"] == sentiment) & (df["type"] == type_)]
            samples.append(layer_data.sample(min(len(layer_data), layer_size)))

    # 合并结果并检查总量
    final = pd.concat(samples)
    if len(final) < total:
        remaining = df[~df.index.isin(final.index)]
        final = pd.concat([final, remaining.sample(total - len(final))])

    return final.sample(frac=1).reset_index(drop=True)


# 调用新抽样函数（替换原抽样逻辑）
final_sample = balanced_stratified_sample(data, total_samples)

# --- 第四步：输出结果（保持不变）---
print("情感分布:", final_sample["sentiment"].value_counts())
print("类型分布:", final_sample["type"].value_counts())
final_sample[["comment", "sentiment", "type"]].to_excel("抽样结果_第二次衰退阶段.xlsx", index=False)
print("抽样完成！结果已保存至Excel。")

# --- 第四步：输出结果 ---
final_sample[["comment", "sentiment", "type"]].to_excel("抽样结果_第二次衰退阶段.xlsx", index=False)
print("抽样完成！结果已保存至Excel。")