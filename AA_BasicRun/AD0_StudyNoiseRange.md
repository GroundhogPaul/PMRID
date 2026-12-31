# 起因

尝试在int8量化的硬件上运行AiRawDns神经网络

# study1: 将AiRawDns的输出直接量化成8bit

结果：contour很明显

# study2：用原图引入抖动

方法：将AiRawDns的带噪输出直接量化成8bit后转12bit取高8位 + AiRawDns的带噪10bit输入转成12bit后取低4位

```python
result = (pred_bayer_FromNN_12bit & 0xFF0) + (pred_bayer_FromNoisy_12bit & 0x00F)
```

结果：

1. 引入的原图噪声尚可

2. contour略有缓解但仍然明显，不可用的那种

# study3: 统计神经网络输出的噪声范围

出发点：目前的8bit量化是将[0,1]量化到8bit的255阶。如果噪声范围小，那么量化噪声为8bit，等效地提高了精度

被统计的数据集：D:/image_database/imx682/realworld_MarkAGain_Unpack

a. 在神经网络内print回加部分的数值范围：[-0.335, 0.349]

b. 用去噪的输出减去输入（比a多了一个clip到[0,1]）: [-0.335, 0.349]



# study4: 在study3的基础上观察是否修正较大的点都是 bad point

对于 imx682 这个 sensor, 归一化到0~1的图像的结果，噪声绝对值0.2以上的几乎都是灯光，噪声绝对值0.125以上几乎也都是高亮区域

# study5: 将噪声范围限制在[-0.125, 0.125]之间，用8bit量化，contour如何

可以，contour只在最黑的地方增强了一点点

对应代码：

# study6: 在8 bit NPU上运行：TODO


