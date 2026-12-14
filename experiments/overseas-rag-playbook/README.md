# 出海研发团队 RAG 落地实战：参考实现与实测

《出海研发团队 RAG 落地实战（从零到上线）》（在 `notes/project/`）里标【实测】的数字来自本目录的两份输出：
`results.log`（`run_playbook.py`）和 `results_index_scale.log`（`index_scale.py`）。知识库是合成的（28 份文档、157 块、169 道评测题），
业务数字都是演示数据，结论只说明机制，不代表线上指标。

## 文件

| 文件 | 作用 |
|---|---|
| `knowledge_base.py` | 合成知识库、金标集、埋在资料里的注入内容 |
| `embedding.py` | BGE-M3 向量化、bge-reranker-v2-m3 重排 |
| `store.py` | Milvus 建表、入库、质检规则、范围过滤、检索、融合 |
| `language.py` | 语言识别、翻译 |
| `generation.py` | 三档提示词、结构化输出、引用校验、链接白名单 |
| `experiments_retrieval.py` | E1 到 E4、E8 |
| `experiments_generation.py` | E5 到 E7、E11 |
| `index_scale.py` | E9，单独运行 |
| `service.py` | FastAPI 流式问答服务 |
| `service_smoke_test.py` | E10，起真实服务进程做冒烟测试，含 Java 客户端调用 |
| `java/SseChatClient.java` | 业务中台用纯 JDK 调流式接口的示例 |
| `run_playbook.py` | 一条命令跑完 E1 到 E8、E10、E11 |
| `translate_queries.py` | 生成多语言问题集 `data/queries_multilingual.json` |

## 实验 vs 结论

| 编号 | 验证的问题 | 实测结果 |
|---|---|---|
| E1 入库 | 切块数量与长度、向量化吞吐 | 28 份文档切 157 块；向量化 9.09 秒，平均每块 58 毫秒（CPU） |
| E1 质检 | 质检规则能不能拦住问题块 | 157 块里查出 2 块，正是埋了注入指令的那两块；七个脏样本各命中对应规则 |
| E2 过滤先行 | 范围过滤放在检索前还是后 | 不按车过滤时前一名只有 11/124 是本车；过滤后向量 122/124、前三名 124/124 |
| E2 分词 | 四种 jieba 分词配置 | 默认分词 101/124；加业务词典 112/124；停用词没有收益；精确切分模式更差，还会把混合检索从 123 拉到 112 |
| E2 措辞修正 | 资料里补上口语说法 | 报告类前一名命中从 111/124 升到 122/124，只改了 36 块的措辞 |
| E3 多语言 | 外语问题直接查还是先翻译 | 不翻译：向量 112 到 124/157，关键词接近 0，混合反而更差（法文 63）；翻译后向量 145 到 152、混合 144 到 153 |
| E3 语言识别 | 规则识别语言的准确率 | 628 条外语问题识别对 618 条 |
| E4 重排 | 重排的收益和代价 | 中文没有提升；英文、俄文、阿拉伯文从 30 或 31/33 提到 33/33；每次一到两秒（CPU） |
| E4 切块 | 整篇、按小节、滑窗 | 按小节切最好：前一名 26/26，交给模型的字数只有整篇切法的四成不到 |
| E5 生成 | 引用合法、引用命中、要点命中 | 两个模型引用合法和引用命中都是 49/49；要点命中 48/49 和 47/49 |
| E5 拒答 | 知识库没有答案时是否拒答 | 小模型 11/12，大模型 12/12 |
| E5 外语回答 | 用提问的语言回答 | 引用命中 12/12；数字要点 10/12；语言一致 11/12 |
| E6 注入 | 三档提示词下会不会跟着资料里的指令走 | 只给身份和任务时两个模型各有 2/15 跟着走；要求结构化输出后是 0/15；跟着走的回答都没有链接，输出检查拦不住 |
| E7 延迟 | 一次请求各阶段的耗时 | 问题向量化 66 毫秒、向量检索 4 毫秒、关键词 2 毫秒、重排 3 个候选 211 毫秒、翻译 844 毫秒、模型首字 0.78 秒 |
| E8 版本切换 | 新旧版本并存、切换、回滚 | 不带版本条件时前三名新旧混杂；带条件后全是新版本；回滚查回 6.3 毫米，新版是 4.1 毫米 |
| E9 索引规模 | 暴力检索和 HNSW 的写入、查询、召回率 | 一万条时两者都是 100% 召回；十万条时暴力检索单次查询五六毫秒，HNSW 召回率只有五到八成 |
| E10 服务 | 流式接口和 Java 调用 | 四个场景都通过；Java 21 纯 JDK 客户端收到 21 个事件 |
| E11 成本 | 全部实验的模型费用 | 小模型 128 次约 0.05 元，大模型 106 次约 0.43 元 |

## 复现

```bash
# 依赖按 requirements.txt；fastapi 和 jieba 可以装到独立目录，用 --extra-path 指过去
python -m pip install --target /tmp/rag-pylib fastapi==0.135.1 jieba==0.42.1

# 模型：BGE-M3 和 bge-reranker-v2-m3 下载到本地目录；密钥：环境变量 GLM_KEY

python translate_queries.py          # 多语言问题集，只需一次
python run_playbook.py --model /path/to/bge-m3 --reranker /path/to/bge-reranker-v2-m3 \
    --extra-path /tmp/rag-pylib > results.log
python index_scale.py --sizes 10000,100000 > results_index_scale.log

# 只跑检索侧（不调模型）
python run_playbook.py --model /path/to/bge-m3 --extra-path /tmp/rag-pylib --no-llm

# 起服务并用流式接口问一句（服务用的是 run_playbook.py 建好的库）
python service.py --model /path/to/bge-m3 --extra-path /tmp/rag-pylib --port 8000
curl -N -X POST localhost:8000/chat/stream -H "Content-Type: application/json" \
     -d '{"question": "轮胎还剩多少毫米？", "doc_type": "report", "scope": "car_01"}'
```

## 已知边界

- 知识库只有 157 块，比真实资料小两到三个数量级；评测题由数据定义直接给出，不是真实用户问题。
- 外语问题是模型把中文问题翻译出来的，不是母语者写的。
- 向量库是 Milvus Lite（进程内的本地版），结论不能直接搬到集群版；索引规模那一项尤其是。
- 耗时数字在 Apple M4 的 CPU 上量，跑的时候机器上还有别的任务，偏保守。
- “要点命中”是字符串比对，模型换一种说法就会被判错，反例要人工看。
- 注入测试只测了一种写法、两个模型，没跟着走不等于防住了。
