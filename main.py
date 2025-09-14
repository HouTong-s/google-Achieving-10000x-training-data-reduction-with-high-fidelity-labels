# 导入所需库
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import torch

# --- 1. 初始化设置和数据模拟 ---

def simulate_data(num_samples=10000):
    """创建一个虚拟的DataFrame来模拟我们的未标注数据。"""
    texts = [f"这是第 {i} 号示例文本。" for i in range(num_samples)]
    return pd.DataFrame({'text': texts})

def llm_zero_shot_labeling(data, prompt="这段文本是正面的还是负面的？"):
    """模拟零样本（zero-shot）LLM进行的初始粗略标注。"""
    # 在真实场景中，你会在这里调用一个强大的LLM API。
    # 在这个模拟中，我们生成带有类别不平衡的随机标签。
    # 假设负类（0）占99%，正类（1）占1%。
    labels = np.random.choice([0, 1], size=len(data), p=[0.99, 0.01])
    data['rough_label'] = labels
    return data

# --- 2. 聚类并寻找冲突样本 ---

def get_embeddings(texts, model_name='paraphrase-multilingual-MiniLM-L12-v2'):
    """为文本列表生成句子嵌入。这里使用一个支持中文的模型。"""
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings

def find_conflicting_samples(data, embeddings, n_clusters=20, n_neighbors=5):
    """对正负样本进行聚类，并找到冲突的样本对。"""
    positive_indices = data[data['rough_label'] == 1].index
    negative_indices = data[data['rough_label'] == 0].index

    # 如果某个类别样本过少，无法进行聚类，则提前返回
    if len(positive_indices) < n_clusters or len(negative_indices) < n_clusters:
        print("警告：正样本或负样本数量过少，无法进行有效聚类。")
        return []

    positive_embeddings = embeddings[positive_indices]
    negative_embeddings = embeddings[negative_indices]

    # 对正、负样本分别进行聚类
    kmeans_pos = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit(positive_embeddings)
    kmeans_neg = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit(negative_embeddings)

    # 为每个正类簇的中心，寻找距离最近的负类簇中心
    conflicting_pairs = []
    # 建立负类簇中心的最近邻搜索器
    neg_neigh_search = NearestNeighbors(n_neighbors=1).fit(kmeans_neg.cluster_centers_)

    for pos_center in kmeans_pos.cluster_centers_:
        # 找到最近的负类簇中心
        distances, indices = neg_neigh_search.kneighbors([pos_center])
        nearest_neg_center_idx = indices[0][0]

        # 找到这个正类簇中的所有样本
        pos_cluster_label = kmeans_pos.predict([pos_center])[0]
        samples_in_pos_cluster_indices = np.where(kmeans_pos.labels_ == pos_cluster_label)[0]

        # 找到对应的最近负类簇中的所有样本
        samples_in_neg_cluster_indices = np.where(kmeans_neg.labels_ == nearest_neg_center_idx)[0]

        # 在这两个冲突的簇之间找到距离最近的一对样本
        pos_samples_in_cluster = positive_embeddings[samples_in_pos_cluster_indices]
        neg_samples_in_cluster = negative_embeddings[samples_in_neg_cluster_indices]

        if len(pos_samples_in_cluster) > 0 and len(neg_samples_in_cluster) > 0:
            # 寻找从正类簇样本到负类簇样本的最近邻
            nn = NearestNeighbors(n_neighbors=1).fit(neg_samples_in_cluster)
            dist, ind = nn.kneighbors(pos_samples_in_cluster)

            # 找到距离最小的那一对
            closest_pos_local_idx = np.argmin(dist)
            closest_neg_local_idx = ind[closest_pos_local_idx][0]

            # 将局部索引转换回原始DataFrame的全局索引
            closest_pos_global_idx = positive_indices[samples_in_pos_cluster_indices[closest_pos_local_idx]]
            closest_neg_global_idx = negative_indices[samples_in_neg_cluster_indices[closest_neg_local_idx]]

            conflicting_pairs.append((closest_pos_global_idx, closest_neg_global_idx))

    # 去重，因为不同簇的搜索可能会找到相同的样本对
    return list(set(conflicting_pairs))

# --- 3. 专家标注 ---

def expert_annotation(data, conflicting_pairs):
    """模拟专家对冲突样本进行标注。"""
    expert_labeled_indices = []
    expert_labels = []
    
    # 将冲突对中的所有样本索引收集起来
    indices_to_label = set()
    for pos_idx, neg_idx in conflicting_pairs:
        indices_to_label.add(pos_idx)
        indices_to_label.add(neg_idx)
    
    expert_labeled_indices = list(indices_to_label)
    
    # 在真实场景中，这里是一个人工标注环节。
    # 这里我们简单地模拟：假设专家的标注与LLM-0的粗标注有90%的一致性。
    original_labels = data.loc[expert_labeled_indices, 'rough_label']
    flip_mask = np.random.rand(len(expert_labeled_indices)) < 0.1 # 10%的概率标签翻转
    simulated_expert_labels = np.where(flip_mask, 1 - original_labels, original_labels)

    expert_data = data.loc[expert_labeled_indices].copy()
    expert_data['expert_label'] = simulated_expert_labels
    return expert_data

# --- 4. 迭代式微调与评估 ---

class CustomDataset(Dataset):
    """自定义数据集类以适配Hugging Face Trainer。"""
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 对文本进行分词和编码
        item = self.tokenizer(self.texts[idx], truncation=True, padding='max_length', max_length=128, return_tensors="pt")
        # 将张量从批次维度中squeeze掉，以适配Trainer
        item = {key: val.squeeze(0) for key, val in item.items()}
        # 添加标签
        item['labels'] = torch.tensor(self.labels[idx])
        return item

def fine_tune_model(train_data, eval_data, model_name='bert-base-chinese'):
    """在专家标注的数据上微调一个Hugging Face模型。"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    train_dataset = CustomDataset(list(train_data['text']), list(train_data['expert_label']), tokenizer)
    eval_dataset = CustomDataset(list(eval_data['text']), list(eval_data['expert_label']), tokenizer)

    training_args = TrainingArguments(
        output_dir='./results',          # 输出目录
        num_train_epochs=3,              # 训练轮次
        per_device_train_batch_size=8,   # 训练批次大小
        per_device_eval_batch_size=8,    # 评估批次大小
        warmup_steps=10,                 # 预热步数
        weight_decay=0.01,               # 权重衰减
        logging_dir='./logs',            # 日志目录
        logging_steps=10,
        evaluation_strategy="epoch",     # 每个epoch评估一次
        save_strategy="epoch",           # 每个epoch保存一次
        load_best_model_at_end=True,     # 结束时加载最优模型
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train()
    return trainer.model, tokenizer

def evaluate_model(model, tokenizer, eval_data):
    """评估模型并计算科恩的Kappa系数。"""
    predictions = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval() # 设置为评估模式

    for text in eval_data['text']:
        inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        predicted_class_id = logits.argmax().item()
        predictions.append(predicted_class_id)

    kappa = cohen_kappa_score(eval_data['expert_label'], predictions)
    return kappa

# --- 主工作流程 ---

if __name__ == '__main__':
    # 1. 初始数据和粗略标注
    # 增加样本量以更好地模拟真实场景
    unlabeled_data = simulate_data(num_samples=20000)
    labeled_data = llm_zero_shot_labeling(unlabeled_data)
    print(f"第一步：初始粗略标注完成。总样本数: {len(labeled_data)}, 正例数: {labeled_data['rough_label'].sum()}")

    # 为整个数据集生成嵌入向量
    print("正在为整个数据集生成嵌入向量...")
    all_embeddings = get_embeddings(list(labeled_data['text']))
    print("嵌入向量生成完毕。")

    # 主动学习循环
    num_iterations = 5
    expert_data_so_far = pd.DataFrame()
    all_labeled_indices = set()

    for i in range(num_iterations):
        print(f"\n--- 主动学习迭代轮次 {i+1} ---")

        # 2. 寻找冲突样本
        conflicting_pairs = find_conflicting_samples(labeled_data, all_embeddings)
        if not conflicting_pairs:
            print("未找到新的冲突样本对，流程提前结束。")
            break
        print(f"找到 {len(conflicting_pairs)} 对冲突样本。")

        # 3. 专家标注
        new_expert_data = expert_annotation(labeled_data, conflicting_pairs)

        # 过滤掉已经标注过的样本
        new_indices = set(new_expert_data.index) - all_labeled_indices
        if not new_indices:
            print("所有找到的冲突样本都已被标注，流程结束。")
            break
        
        all_labeled_indices.update(new_indices)
        
        # 将新的、未重复的专家数据添加到总数据集中
        expert_data_so_far = pd.concat([expert_data_so_far, new_expert_data.loc[list(new_indices)]])
        print(f"新增专家样本数: {len(new_indices)}, 累计专家样本总数: {len(expert_data_so_far)}")

        # 4. 微调与评估
        if len(expert_data_so_far) >= 20: # 确保有足够的数据进行划分
            # 将专家数据划分为训练集和评估集
            train_expert_data = expert_data_so_far.sample(frac=0.8, random_state=42)
            eval_expert_data = expert_data_so_far.drop(train_expert_data.index)
            
            print(f"开始微调模型... 训练集大小: {len(train_expert_data)}, 评估集大小: {len(eval_expert_data)}")
            
            # 确保评估集中至少有两个类别，否则kappa无法计算
            if len(eval_expert_data['expert_label'].unique()) < 2:
                print("评估集中只包含一个类别，跳过本轮评估。")
                continue

            model, tokenizer = fine_tune_model(train_expert_data, eval_expert_data)
            kappa_score = evaluate_model(model, tokenizer, eval_expert_data)
            print(f"迭代轮次 {i+1} 结束后的科恩Kappa系数: {kappa_score:.4f}")

            # 在真实场景中，你可以用微调后的模型更新'rough_label'，然后重复整个流程。
            # 为简化模拟，我们继续从原始的粗标签中寻找新的冲突样本，以展示专家数据的累积效果。
        else:
            print("专家数据量过少，跳过本轮微调。")
