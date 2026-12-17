起因：尝试在int8量化的硬件上运行AiRawDns神经网络



study1: 将AiRawDns的输出直接量化成8bit

结果：contour很明显



study2: 将AiRawDns的带噪输出直接量化成8bit后转12bit取8位 + AiRawDns的带噪10bit输入转成12bit后取低4位

```python
result = (pred_bayer_FromNN_12bit & 0xFF0) + (pred_bayer_FromNoisy_12bit & 0x00F)
```

结果：

1. 引入的原图噪声尚可

2. contour略有缓解但仍然明显
   
   

study3: 统计神经网络输出的噪声范围

被统计的数据集：D:/image_database/imx682/realworld_MarkAGain_Unpack

a. 在神经网络内print回加部分的数值范围：[-0.335, 0.349]

b. 用去噪的输出减去输入（比a多了一个clip到[0,1]）: [-0.335, 0.349]



study4: 在study3的基础上观察是否修正较大的点都是 bad point


