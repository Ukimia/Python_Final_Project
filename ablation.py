"""对比三组图像位置编码。只修改内存中的副本，不改动权重文件。"""
import csv

from test import Test
import numpy as np


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        csv.writer(file).writerows(rows)


def rank_queries(model, scores, name, details):
    """分别沿行和列检索，记录正确配对与最佳非原配的分差。"""
    metrics = []
    for direction, matrix in [('I2T', scores), ('T2I', scores.T)]:
        margins = []
        hits = 0
        for i, values in enumerate(matrix):
            order = list(model.rank(values))
            rival = next(j for j in order if j != i)
            margin = values[i] - values[rival]
            margins.append(margin)
            hits += int(order[0] == i)
            # 输出编号从 1 开始，与热力图、图库编号一致。
            details.append([
                name, direction, i + 1, order[0] + 1, order.index(i) + 1,
                values[i], rival + 1, values[rival], margin,
            ])
        metrics.extend([hits, np.mean(margins)])
    return metrics


def main():
    lab = Test()
    enc = lab.model.image_encoder
    original = enc.position
    assert original.shape == (50, 768)
    out = lab.root / 'ablation_results'
    out.mkdir(exist_ok=True)
    summary, details = [], []

    def evaluate(name, images):
        summary.append(measure(lab, name, images, out, details))

    evaluate('baseline', lab.images)
    try:
        for name, start in [('no_position', 0), ('no_patch_position', 1)]:
            enc.position = original.copy()
            enc.position[start:] = 0
            images = encode_gallery(lab)
            evaluate(name, images)
    finally:
        enc.position = original

    save(out / 'summary.csv', [[
        'condition', 'paired_mean', 'other_mean', 'gap', 'loss',
        'I2T_hits', 'I2T_mean_margin', 'T2I_hits', 'T2I_mean_margin',
    ]] + summary)
    save(out / 'queries.csv', [[
        'condition', 'direction', 'query_id', 'top_id', 'correct_rank',
        'correct_score', 'rival_id', 'rival_score', 'margin',
    ]] + details)
    gallery = [[i + 1, row['image'], row['text']] for i, row in enumerate(lab.gallery)]
    save(out / 'gallery.csv', [['id', 'image', 'text']] + gallery)
    print(f'结果目录：{out}')


def encode_gallery(lab):
    """每次更改位置编码后重新计算图像特征，保持文本特征不变。"""
    return np.concatenate([
        lab.model.encode_image(lab.root / 'demo_data' / row['image'])
        for row in lab.gallery
    ])


def measure(lab, name, images, out, details):
    scores = lab.model.similarity(images, lab.texts)
    n = len(lab.gallery)
    assert scores.shape == (n, n) and np.isfinite(scores).all()
    np.testing.assert_allclose((images ** 2).sum(axis=1), 1, atol=1e-5)
    np.savetxt(out / (name + '.csv'), scores, delimiter=',', fmt='%.9g')

    prior = lab.root / 'experiment_results' / 'matrix.csv'
    if name == 'baseline' and prior.exists():
        reference = np.loadtxt(prior, delimiter=',', skiprows=1)[:, 1:]
        np.testing.assert_allclose(scores, reference, atol=5e-5)

    paired = np.diag(scores).mean()
    other = scores[~np.eye(n, dtype=bool)].mean()
    loss = lab.model.contrastive_loss(images, lab.texts)
    metrics = rank_queries(lab.model, scores, name, details)
    labels = {
        'baseline': '完整位置编码',
        'no_position': '清零全部位置编码',
        'no_patch_position': '仅保留 CLS 位置编码',
    }
    print(f'{labels[name]}：图搜文 {metrics[0]}/{n}，文搜图 {metrics[2]}/{n}，'
          f'原配均值 {paired:.4f}，非原配均值 {other:.4f}，'
          f'均值差 {paired - other:.4f}，损失 {loss:.6g}', flush=True)
    return [name, paired, other, paired - other, loss, *metrics]


if __name__ == '__main__':
    main()
