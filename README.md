# 用 NumPy 实现 OpenCLIP 图文检索

深圳大学《Python 程序设计》课程大作业。输入一段英文，可以从候选图库中找到最匹配的图片。输入一张本地图片，也可以找出最匹配的图片描述和新闻标题。

项目基于课程提供的 OpenCLIP ViT-B/32 模型和已微调权重。我用 NumPy 完成了 9 个练习中的图像编码、文本编码、相似度计算和对比损失。课程提供了预处理、权重加载、部分模型组件和测试脚本。项目运行时直接使用已有权重，无需训练。

[原始英文作业说明](docs/student-lab.md) · [演示数据说明](demo_data/README.md)

## 快速运行

在 Windows PowerShell 中打开项目根目录，也就是 `test.py` 所在的文件夹。

**先准备权重。** 从课程提供的项目压缩包中取出 `openclip.npz`，放在 `test.py` 旁边。这个文件包含模型权重和文本分词所需的数据，未上传到 GitHub。默认演示需要的 10 组图文和测试参考值已包含在 `demo_data/` 中。

首次使用时，创建虚拟环境并安装依赖。本地使用 Python 3.13.6、NumPy 2.5.4 和 Pillow 13.0.0。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pillow
```

已有可用的虚拟环境时，可以直接启动交互模式。

```powershell
.\.venv\Scripts\python.exe test.py
```

等待模型加载完成，看到输入提示后，每次输入一条查询并按回车。

| 输入示例 | 输出 |
| --- | --- |
| `a person riding a bicycle` | 候选库中最匹配的一张图片的路径 |
| `C:\photos\cat.jpg`（换成实际图片路径） | 候选库中最匹配的一条描述和标题 |
| `q` | 退出程序 |

默认候选库只有 10 组图文。即使库中没有完全符合描述的图片，程序也会返回得分最高的一项。

### 单次查询与导出

在 PowerShell 中运行以下命令，可以直接检索并把结果导出到 `results` 目录。

```powershell
.\.venv\Scripts\python.exe test.py --text "a basketball player" --output results
.\.venv\Scripts\python.exe test.py --image ".\demo_data\images\n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg" --output results
```

## 实现思路

模型把一张图片和一段文字分别转换成 512 个数，再比较两个向量的方向。两个向量都经过长度归一化，因此直接做点积就能得到余弦相似度。分数越高，模型认为这对图文越匹配。

| 练习 | 代码 | 实现内容 |
| --- | --- | --- |
| TODO-01 | [image_encoder.py](image_encoder.py) | 将 224 × 224 的图片按行切成 49 个 32 × 32 的图块，每块展开为 3072 个数。 |
| TODO-02～04 | [image_encoder.py](image_encoder.py) | 拆分注意力头，计算注意力分数和稳定的 softmax，再连接多层感知机与两条残差路径。 |
| TODO-05～06 | [image_encoder.py](image_encoder.py) | 将图块映射到 768 维，加入 CLS 和位置信息。经过 12 层 Transformer 后，取出 CLS 作为整张图的表示，投影到 512 维并归一化。 |
| TODO-07 | [text_encoder.py](text_encoder.py) | 用因果注意力处理文本，每个位置只能看到自身及之前的内容。取第一个结束标记 EOT 的向量，投影到 512 维并归一化。 |
| TODO-08 | [clip.py](clip.py) | 计算 N 张图片与 M 段文字之间的相似度，得到 N 行 M 列的分数矩阵。 |
| TODO-09 | [clip.py](clip.py) | 对按顺序配对的图文，分别计算以图搜文和以文搜图的交叉熵损失，再取平均值。 |

## 测试与结果

在项目根目录运行 [test.py](test.py) 的自动检查。

```powershell
.\.venv\Scripts\python.exe test.py --check
```

下表记录了默认候选库上的一次本地测试结果。

| 检查项 | 结果 |
| --- | --- |
| 图像和文本向量 | 在测试设定的误差范围内与课程提供的 FP32 参考值一致 |
| 双向对比损失 | `1.29219425e-05`，通过有限且非负检查 |
| 以文搜图 | 5 个案例的首位结果均符合预期 |
| 以图搜文 | 5 个案例的首位结果均符合预期 |

**10/10 表示通过了 10 个精选测试案例。** 这些案例用于检查实现是否符合预期，无法据此推算完整数据集上的准确率。

根目录的 `data.csv` 保存了 20,000 条来源记录。若要使用 `--full-gallery`，还需要课程另行提供的完整数据和匹配的参考特征。仅运行默认演示和自动检查时无需准备这些文件。

## 补充实验：图像位置编码对检索的影响

在项目根目录运行以下命令。两个脚本使用同一套课程权重和默认图库，无需重新训练。

```powershell
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe ablation.py
```

[相似度实验](experiment.py) 将 10 张图片与 10 段图库原文两两比较，生成 [热力图](experiment_results/heatmap.png)。矩阵每行对应一张图，每列对应一段文字。对角线上的 10 个分数来自原始配对，其余 90 个分数来自非原配组合。

[消融实验](ablation.py) 固定图片、文本和其他模型参数，只在推理时改变图像位置编码。第 0 行是 CLS 的位置向量，第 1 至 49 行是图块的位置向量。三组都保留 CLS 标记和图块内容。每组重新使用相应的图像特征，按行、按列各检索 10 次，统计排在第一位的原配数量。

| 条件 | 图搜文 | 文搜图 | 原配均值 | 非原配均值 | 均值差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整位置编码 | 10/10 | 10/10 | 0.7822 | 0.5475 | 0.2347 |
| 清零全部图像位置编码 | 8/10 | 10/10 | 0.6931 | 0.5677 | 0.1254 |
| 仅保留 CLS 的位置编码 | 8/10 | 10/10 | 0.6816 | 0.5621 | 0.1195 |

清零全部图像位置编码后，两类组合的平均分差缩小约 47%。第 3、4 张图片的正确描述分别从第一名降到第三名和第二名。仅保留 CLS 的位置编码时，这两次错误仍然存在。结论限于当前模型和这 10 组精选样本。

[实验汇总](ablation_results/summary.csv) 记录各组均值和损失。[逐条排名](ablation_results/queries.csv) 中的 I2T 表示图搜文，T2I 表示文搜图。编号与 [图库清单](ablation_results/gallery.csv) 一致，从 1 开始。重新运行脚本会更新对应的结果文件。
