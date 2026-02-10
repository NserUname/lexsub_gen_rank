from typing import List

def compute_f1(preds: List[str], gold_dic: dict, k: int):
    """计算 top-k 下的 F1 分数"""
    if len(preds) == 0:
        return 0.0
    num_topk = min(k, len(preds))   # lenient而言，preds 可能小于 k
    # num_relevant = len([word for word in gold_dic if gold_dic[word]>50])  # 计算 gold 中的相关词数量，同样只考虑权重大于50的词
    num_relevant=len(gold_dic)  # 计算 gold 中的相关词数量，考虑所有词
    retrieved = [w for w in preds if w in gold_dic]

    precision = len(retrieved) / num_topk if k > 0 else 0.0
    recall = len(retrieved) /  min(num_topk,num_relevant) if num_relevant > 0  else 0.0

    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)

def evaluate_single_instance_fa_fc(
    gold_substitutes: List[str],
    gold_weights: list[int],
    pred_substitutes: List[str],
    k: int
):
    # 先构造 dict，方便后续按词查权重
    gold_dict = dict(zip(gold_substitutes, gold_weights))
    # 划分 gold 成 acceptable 和 conceivable
    accept_set = set(w for w in gold_substitutes if gold_dict.get(w, 0) > 50)
    conceiv_set = set(w for w in gold_substitutes if 0 < gold_dict.get(w, 0)) # 大于0就行！！！而不是限制在50

    accept_dict  = {w: gold_dict[w] for w in accept_set}
    conceiv_dict = {w: gold_dict[w] for w in conceiv_set}

    # strict：不变
    preds_strict = pred_substitutes
    # lenient：只保留出现在 gold 中的预测
    gold_set_all = set(gold_substitutes)
    preds_lenient = [w for w in pred_substitutes if w in gold_set_all]

    # 分别计算 F1
    results = {
        'strict_Fa': compute_f1(preds_strict, accept_dict, k),
        'strict_Fc': compute_f1(preds_strict, conceiv_dict, k),
        'lenient_Fa': compute_f1(preds_lenient, accept_dict, k),
        'lenient_Fc': compute_f1(preds_lenient, conceiv_dict, k),
    }

    return results