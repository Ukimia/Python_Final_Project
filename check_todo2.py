import numpy as np
from image_encoder import MultiHeadAttention

# 创建一个只用于检查 split_heads 的对象
attention = MultiHeadAttention.__new__(MultiHeadAttention)
attention.heads = 2
attention.head_dim = 2

# 1 个样本，3 个位置，每个位置有 4 个数字。
x = np.array([
    [
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [11, 22, 33, 44],
    ]
])

result = attention.split_heads(x)

# 每个位置的前两个数字属于头0，后两个属于头1。
expected = np.array([
    [
        [[10, 20], [50, 60], [11, 22]],  # 头0
        [[30, 40], [70, 80], [33, 44]],  # 头1
    ]
])

assert result is not None, "没有返回结果，请检查 return"
assert result.shape == (1, 2, 3, 2), f"输出形状错误：{result.shape}"
np.testing.assert_array_equal(result, expected)

print("小例子通过：形状和数字排列都正确。")

# 再检查项目实际使用的两种配置，同时检查多个样本。
for width, heads in [(768, 12), (512, 8)]:
    attention.heads = heads
    attention.head_dim = 64

    x = np.arange(2 * 3 * width).reshape(2, 3, width)
    result = attention.split_heads(x)

    assert result.shape == (2, heads, 3, 64)

    # 每个头应拿到原数组中对应的连续64个特征。
    for b in range(2):
        for h in range(heads):
            for position in range(3):
                np.testing.assert_array_equal(
                    result[b, h, position],
                    x[b, position, h * 64:(h + 1) * 64]
                )

    print(f"D={width}，H={heads}：通过。")

print("TODO-02 所有检查通过。")