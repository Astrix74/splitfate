# h5ad 读入样例

两个文件均为手工构造的模拟注释，由对应版本的 `AnnData.write_h5ad` 写出。它们只含测试所需的细胞注释和坐标，没有真实细胞的数据。测试使用 h5py 离线读取，无需安装 anndata。

| 文件 | 写入环境 | 覆盖的编码 |
|---|---|---|
| `anndata-0.10.9.h5ad` | Python 3.12，anndata 0.10.9，pandas 2.3.3 | 具名行索引、带缺失的分类、可空整数和布尔值、稠密坐标 |
| `anndata-0.14.0.h5ad` | Python 3.14，anndata 0.14.0，pandas 3.1.2 | 同上，另用 `allow_write_nullable_strings` 写入可空字符串列 `notes` |

`test_anndata_files` 逐列核对原值。`test_old_layout` 在临时目录构造更早的复合表和 `__categories`，`test_damaged` 验证异常文件的报错。
