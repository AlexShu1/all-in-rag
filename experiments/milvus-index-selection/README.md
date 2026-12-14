# Milvus 索引类型、差异与选型、查询优化：配套实验

《Milvus 索引类型、差异与选型、查询优化（系统版）》（在 `notes/agent/`）里标【实测】的数字全部来自本目录的 `results.log`。
实验跑在 Milvus Lite 3.2.2 加 pymilvus 2.5.11 上（Apple M4，Python 3.12），只说明机制和趋势，不代表集群版的性能。

## 文件

| 文件 | 作用 |
|---|---|
| `dataset.py` | 语料切块、精确最近邻、合成向量、过滤字段的取值 |
| `encode_corpus.py` | 用 BGE-M3 把仓库里的文本向量化；必须单独一个进程，原因见下面“本机版的坑” |
| `support_matrix.py` | E1 本机支持哪些索引、功能和写法 |
| `index_lab.py` | E2 到 E4、E6、E7：一万条真实向量上的索引比较、过滤、返回条数、规模对比、库文件构成 |
| `scale_lab.py` | E5 规模实验（合成向量，一万到十万条），单独运行 |
| `run_index_lab.py` | 一条命令跑完全部实验，每个阶段一个子进程 |
| `check_doc.py` | 核对文档里标【实测】的数字是不是都能在 `results.log` 里找到 |
| `results.log` | 文档引用的实验输出（2026-12-12） |
| `requirements.txt` | 实测时的依赖版本 |

## 实验 vs 结论

| 编号 | 验证的问题 | 实测结果 |
|---|---|---|
| E1 支持矩阵 | 本机版支持哪些索引、功能和写法 | 建集合时带索引参数，19 种浮点索引名全部不报错；落盘后再建索引，只认 FLAT、BRUTE_FORCE、AUTOINDEX、HNSW、HNSW_SQ、IVF_FLAT、IVF_SQ8；标量索引只有 INVERTED；同一个进程先 `import torch` 再建 HNSW 或 IVF 索引，进程以信号 11 崩溃 |
| E2 查询参数 | `ef`、`nprobe` 怎么影响召回和延迟 | HNSW 的 `ef` 从 16 到 64，召回 98.1% 到 99.9%；IVF_FLAT 的 `nprobe` 从 1 到 128，召回 54.8% 到 100.0%，中位延迟只从 4.53 涨到 5.45 毫秒 |
| E2 建索引参数 | `M`、`efConstruction`、`nlist` 有没有被用上 | 没有。取极端值和常规配置比，查询结果逐条一致 100.0%；`nlist` 设 8、128、1024，索引文件里都是 128 个簇 |
| E3 过滤 | 过滤条件对召回、返回条数、延迟的影响 | 按租户过滤到剩约 1%：HNSW 召回 56.0%、平均返回 8.5 条，IVF_FLAT 召回 44.9%、平均返回 7.9 条，FLAT 召回 100.0%；建不建标量索引，召回和返回条数一模一样 |
| E4 返回条数 | 取前 10、100、1000 条 | 取前 1000 条时三种索引都在 233 毫秒上下；IVF_FLAT（`nprobe` 固定取 32）的召回只有 81.4% |
| E5 规模 | 一万到十万条合成向量 | 十万条时 HNSW 的召回只有三到七成，延迟不比 FLAT 好；这是本机版的局限，不是 HNSW 算法的结论 |
| E6 真实向量规模 | 两千到一万条真实向量 | FLAT 的中位延迟从 3.55 涨到 9.05 毫秒，HNSW 从 3.01 到 4.64 毫秒，召回不低于 99.9% |
| E7 库文件构成 | 库目录里原始数据和索引文件各占多少 | 一万条数据：原始数据 39.8 MB，每种索引都一样；索引文件 FLAT 39.1、HNSW 40.4、HNSW_SQ 11.1、IVF_FLAT 39.6、IVF_SQ8 10.4 MB |

## 本机版的坑

- **建索引参数被静默忽略**：只有查询参数 `ef`、`nprobe` 生效。`M`、`efConstruction`、`nlist` 的结论只能查官方文档，或者上正式版验证。
- **先 `import torch` 再建图索引或倒排查引，进程直接崩溃**：没有任何报错，退出码 139。所以向量化放在 `encode_corpus.py` 里单独跑，其余脚本都不导入 torch。
- **建集合时带 `index_params` 不校验类型**：DISKANN、GPU 索引全都能“建成功”，落盘以后 `create_index()` 才报错。
- **不报错不等于生效**：E1 里 feature 一组只证明能跑通，不证明分区键、迭代过滤这些功能在本机版上真的起了作用。

## 复现

```bash
# 依赖按 requirements.txt；模型：BGE-M3 下载到本地目录
python run_index_lab.py --model /path/to/bge-m3 --cache /tmp/real_vectors.npz > results.log

# 只跑某几个阶段：support、baseline、hnsw、ivf、buildparams、unlisted、filter、topk、realscale、files、scale
python run_index_lab.py --cache /tmp/real_vectors.npz --stages hnsw,filter

# 重跑以后检查文档里的数字有没有过期
python -I check_doc.py "../../notes/agent/Milvus 索引类型、差异与选型、查询优化（系统版）.md" results.log
```

`results.log` 里夹着的 `ERROR`、`WARNING` 行是依赖库打到标准错误上的内容，多数是 E1 里预期会失败的尝试。

## 已知边界

- 本机版不是正式版：绝对延迟、吞吐、内存都不代表生产。
- 真实向量只有一万条；十万条的实验用的是合成向量。
- 延迟都是单线程的结果：E2 到 E4、E6 是逐条查询的中位数，E5 是 50 个查询放在一次请求里的平均值，两者不能直接比。没有测并发。
- 查询向量取自库里的数据，比线上真实问题“好搜”。
- 库文件大小是整个库目录的大小，里面包含一份原始数据，不等于加载到内存后的大小。
- 现在这份 `results.log` 里，E7 是补跑以后追加在末尾的；从头跑一遍，E7 会排在 E5 前面。
