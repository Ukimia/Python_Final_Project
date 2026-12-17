"""运行 python experiment.py，使用课程默认图库，无需重新训练。"""
from test import Test
from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerows(rows)

def heatmap(scores, out):
    canvas = Image.new('RGB', (1500, 1260), 'white')
    draw = ImageDraw.Draw(canvas)
    def label(x, y, value, size, color='#142F49', anchor='lm'):
        font = ImageFont.truetype('msyh.ttc', size)
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)
    label(66, 67, '10 组图文的余弦相似度', 46)
    label(66, 143, '行代表图片，列代表文本。相同编号表示原始配对，颜色越深代表相似度越高。', 27)
    low, high = scores.min(), scores.max()
    for i in range(len(scores)):
        label(230+126*i, 220, f'文 {i+1:02}', 24, anchor='mm')
        label(54, 296+91*i, f'图 {i+1:02}', 24)
        for j, score in enumerate(scores[i]):
            x, y = 168+126*j, 251+91*i
            t = float((score-low)/(high-low)) if high>low else 0
            rgb = tuple(round(a+(b-a)*t) for a,b in zip((237,246,251),(8,58,108)))
            draw.rectangle((x,y,x+122,y+87),fill=rgb)
            label(x+61,y+44,f'{score:.3f}',26,'white' if t>.55 else '#102840','mm')
    label(65,1200,f'色阶范围 {low:.3f} 至 {high:.3f}     数值保留三位小数，排名使用原始分数。',24)
    canvas.save(out/'heatmap.png')

def main():
    lab = Test()
    out = Path(__file__).resolve().parent / 'experiment_results'
    out.mkdir(exist_ok=True)
    # 第 i 行是图片 i 和全部文本的匹配分数。
    scores = lab.model.similarity(lab.images, lab.texts)
    n = len(lab.gallery)
    assert scores.shape == (n,n) and n == 10 and np.isfinite(scores).all()
    assert len(set(row['article_id'] for row in lab.gallery)) == n
    save_csv(out/'matrix.csv', [['图片编号']+list(range(1,n+1))] +
             [[i+1]+list(row) for i,row in enumerate(scores)])
    save_csv(out/'pairs.csv', [['编号','原图','文本']]+
             [[i+1,row['image'],row['text']] for i,row in enumerate(lab.gallery)])
    # 对角线是原配，其他位置是图库中未配对的组合。
    paired = np.diag(scores)
    other = scores[~np.eye(n,dtype=bool)]
    lines = [f'原配 {paired.size} 组，均值 {paired.mean():.6f}',
             f'非原配 {other.size} 组，均值 {other.mean():.6f}',
             f'均值差 {paired.mean()-other.mean():.6f}']
    records = [['方向','查询编号','首位编号','原配分数','最强非原配编号','最强非原配分数','分差']]
    for direction, matrix in [('图搜文',scores),('文搜图',scores.T)]:
        hits = 0
        margins = []
        for i,row in enumerate(matrix):
            order = lab.model.rank(row)
            best = int(order[0])
            rival = next(int(j) for j in order if j != i)
            margin = float(row[i]-row[rival])
            hits += int(best == i)
            margins.append(margin)
            records.append([direction,i+1,best+1,row[i],rival+1,row[rival],margin])
        lines.append(f'{direction} Top-1 {hits}/{n}，最小分差 {min(margins):.6f}，查询编号 {np.argmin(margins)+1}')
    save_csv(out/'ranking.csv',records)
    summary = '\n'.join(lines)
    print(summary,flush=True)
    (out/'summary.txt').write_text(summary,encoding='utf-8')
    heatmap(scores,out)

if __name__ == '__main__':
    main()
