# 离线测试

从仓库根目录运行 `uv run pytest`。各测试文件的用途见[验证索引](../docs/code/verification.md)。

[姐妹网络测试](benches/test_sister.py)用合成数据核对留出隔离、方向估计、分类、顺序检验和重复内重抽。[iEP 制表测试](benches/test_iep.py)核对索引与早期体检。两者都不读取真实的第 21 天标签。

[缩放测试](benches/test_scaling.py)核对逐细胞训练的权重、选参和配对分差。[姐妹抽样测试](benches/test_dose.py)核对共用尺度的事后比较和原有预测。
