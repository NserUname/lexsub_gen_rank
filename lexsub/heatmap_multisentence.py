import matplotlib.pyplot as plt
import numpy as np



def plot_attention_vs_ig1(sentences, attn_scores, ig_scores,save_path=None):
    num_sentences = len(sentences)
    fig, axes = plt.subplots(num_sentences, 2, figsize=(14, 2.5 * num_sentences))

    for i, words in enumerate(sentences):
        for j, scores in enumerate([attn_scores[i], ig_scores[i]]):
            scores = np.array(scores)
            scores = scores / (np.max(scores) + 1e-8)

            axes[i, j].imshow(scores[np.newaxis, :], aspect="auto")
            axes[i, j].set_xticks(range(len(words)))
            axes[i, j].set_xticklabels(words, rotation=45, ha="right")
            axes[i, j].set_yticks([])

            if i == 0:
                axes[i, j].set_title("Attention" if j == 0 else "Integrated Gradients")

        axes[i, 0].set_ylabel(f"S{i+1}", rotation=0, labelpad=20)

    plt.savefig(save_path, dpi=300)
    plt.tight_layout()
    plt.show()

def plot_attention_vs_ig(
    sentences,
    attn_scores,
    ig_scores,
    save_path="attention_vs_ig.png"
):
    num_sentences = len(sentences)
    fig, axes = plt.subplots(num_sentences, 2, figsize=(14, 2.5 * num_sentences))

    for i, words in enumerate(sentences):
        for j, scores in enumerate([attn_scores[i], ig_scores[i]]):
            scores = np.array(scores)
            scores = scores / (np.max(scores) + 1e-8)

            axes[i, j].imshow(scores[np.newaxis, :], aspect="auto")
            axes[i, j].set_xticks(range(len(words)))
            axes[i, j].set_xticklabels(words, rotation=45, ha="right")
            axes[i, j].set_yticks([])

            if i == 0:
                axes[i, j].set_title(
                    "Attention" if j == 0 else "Integrated Gradients"
                )

        axes[i, 0].set_ylabel(f"S{i+1}", rotation=0, labelpad=20)

    plt.tight_layout()

    # ⭐ 保存高分辨率图片
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_attention_vs_ig_with_values(
    sentences,
    attn_scores,
    ig_scores,
    save_path="attention_vs_ig_with_values.png"
):
    num_sentences = len(sentences)
    fig, axes = plt.subplots(num_sentences, 2, figsize=(14, 2.5 * num_sentences))

    for i, words in enumerate(sentences):
        for j, scores in enumerate([attn_scores[i], ig_scores[i]]):
            scores = np.array(scores)
            scores = scores / (np.max(scores) + 1e-8)

            axes[i, j].imshow(scores[np.newaxis, :], aspect="auto")
            axes[i, j].set_xticks(range(len(words)))
            axes[i, j].set_xticklabels(words, rotation=45, ha="right")
            axes[i, j].set_yticks([])

            # ⭐ 叠加数值
            for k, value in enumerate(scores):
                axes[i, j].text(
                    k, 0,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value < 0.7 else "red"
                )

            if i == 0:
                axes[i, j].set_title(
                    "Attention" if j == 0 else "Integrated Gradients"
                )

        axes[i, 0].set_ylabel(f"S{i+1}", rotation=0, labelpad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


import matplotlib.pyplot as plt
import numpy as np

def plot_attention_vs_ig_with_values1(
    sentences,
    attn_scores,
    ig_scores,
    save_path="attention_vs_ig_with_values.png"
):
    num_sentences = len(sentences)
    fig, axes = plt.subplots(num_sentences, 2, figsize=(14, 2.5 * num_sentences))

    for i, words in enumerate(sentences):
        for j, scores in enumerate([attn_scores[i], ig_scores[i]]):
            scores = np.array(scores)
            # scores = scores / (np.max(scores) + 1e-8)

            # ⭐ 使用红色系 heatmap
            im = axes[i, j].imshow(
                scores[np.newaxis, :],
                aspect="auto",
                cmap="Reds",
                # vmin=0.0,
                # vmax=1.0
                vmin=np.min(scores),  # 或者设置为 0
                vmax=np.max(scores)   # 或者你知道的最大值
            )

            axes[i, j].set_xticks(range(len(words)))
            axes[i, j].set_xticklabels(words, rotation=45, ha="right")
            axes[i, j].set_yticks([])

            # ⭐ 数值颜色自适应背景
            for k, value in enumerate(scores):
                axes[i, j].text(
                    k, 0,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value > (np.max(scores) * 0.6)  else "black"
                )

            if i == 0:
                axes[i, j].set_title(
                    "Attention" if j == 0 else "Integrated Gradients"
                )

        axes[i, 0].set_ylabel(f"S{i+1}", rotation=0, labelpad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


sentences = [
    ["The", "man", "sat", "quietly","on", "the", "river","bank"],
    ["She", "deposited", "the", "money", "in", "the", "bank", "yesterday"],
    ["The", "bank", "approved", "the", "loan", "after", "careful", "review"]
]

# 模拟 attribution（Attention 或 IG）
attributions1 = [
    [-0.0025,  0.0015, -0.0054, -0.0009,  0.0009, -0.0015,  0.0031,  0.0004,
         0.0060,  0.0008],
    [-0.0024, -0.0003, -0.0029, -0.0073, -0.0006, -0.0017,  0.0043,  0.0043,
         0.0013, -0.0006],
    [ 0.0007,  0.0015, -0.0027, -0.0027,  0.0042,  0.0011,  0.0031, -0.0007,
         0.0025, -0.0019]
]

attentiongs1=[
    [0.0400, 0.0175, 0.0179, 0.0247, 0.0152, 0.0506, 0.0559, 0.0671, 0.0283,
        0.0220],
    [0.0254, 0.0194, 0.0261, 0.0231, 0.0318, 0.0673, 0.0770, 0.0296, 0.0291,
        0.0169],
    [0.0348, 0.0755, 0.0373, 0.0457, 0.0345, 0.0271, 0.0170, 0.0138, 0.0199,
        0.0203]
]


attributions = [
    [ 0.0015, -0.0054, -0.0009,  0.0009, -0.0015,  0.0031,  0.0004,
         0.0060],
    [ -0.0003, -0.0029, -0.0073, -0.0006, -0.0017,  0.0043,  0.0043,
         0.0013],
    [0.0015, -0.0027, -0.0027,  0.0042,  0.0011,  0.0031, -0.0007,
         0.0025]
]

attentiongs=[
    [ 0.0175, 0.0179, 0.0247, 0.0152, 0.0506, 0.0559, 0.0671, 0.0283,
      ],
    [ 0.0194, 0.0261, 0.0231, 0.0318, 0.0673, 0.0770, 0.0296, 0.0291,
      ],
    [ 0.0755, 0.0373, 0.0457, 0.0345, 0.0271, 0.0170, 0.0138, 0.0199,
     ]
]


# 最终版本
import matplotlib.pyplot as plt
import numpy as np

def plot_attention_vs_ig2(sentences, attn_scores, ig_scores, save_path="attention_vs_ig.png"):
    num_sentences = len(sentences)
    fig, axes = plt.subplots(num_sentences, 2, figsize=(14, 2.5 * num_sentences))

    for i, words in enumerate(sentences):
        for j, scores in enumerate([attn_scores[i], ig_scores[i]]):
            scores = np.array(scores)
            exp_scores = np.exp(scores)  # 减去 max 防止溢出
            scores = exp_scores / np.sum(exp_scores)

            
            # Attention 用 Reds，IG 用 RdBu_r，区分正负
            if j == 0:
                cmap = "Reds"
                vmin = np.min(scores)
                vmax = np.max(scores)
            else:
                cmap = "RdBu_r"
                vmin = -np.max(np.abs(scores))
                vmax = np.max(np.abs(scores))
            
            im = axes[i, j].imshow(
                scores[np.newaxis, :],
                aspect="auto",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax
            )
            
            axes[i, j].set_xticks(range(len(words)))
            axes[i, j].set_xticklabels(words, rotation=45, ha="right")
            axes[i, j].set_yticks([])

            # 数值显示四位小数
            for k, value in enumerate(scores):
                color = "white" if (j == 0 and value > (vmax*0.6)) or (j == 1 and abs(value) > (vmax*0.6)) else "black"
                axes[i, j].text(
                    k, 0, f"{value:.4f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=color
                )
            
            if i == 0:
                axes[i, j].set_title("Attention" if j == 0 else "Integrated Gradients")
        
        axes[i, 0].set_ylabel(f"S{i+1}", rotation=0, labelpad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()



plot_attention_vs_ig2(
    sentences,
    attentiongs,
    attributions,
    save_path="ig_atten_softmax.png"
)
